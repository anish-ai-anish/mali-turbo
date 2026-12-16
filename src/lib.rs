//! MaliTurbo - a client-side GPU / memory optimizer for Minecraft Bedrock on
//! Android (arm64-v8a).  Loaded by LeviLauncher into libminecraftpe.so.
//!
//! Design rules:
//!   * Zero gameplay / packet hooks.  Only rendering and allocator behaviour.
//!   * Zero panics and zero unwrap/expect anywhere on an FFI boundary.
//!   * Every fallible operation degrades gracefully and is logged under the
//!     Android logcat tag "MaliTurbo".

use jni::objects::{JObject, JString, JValue};
use jni::JavaVM;
use log::{error, info, warn};
use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const GL_MULTISAMPLE: u32 = 0x809D;
const GL_FASTEST: u32 = 0x1101;
const GL_GENERATE_MIPMAP_HINT: u32 = 0x8192;
const GL_FRAGMENT_SHADER_DERIVATIVE_HINT: u32 = 0x8B8B;
const GL_LINEAR_MIPMAP_LINEAR: u32 = 0x2703;
const GL_LINEAR_MIPMAP_NEAREST: u32 = 0x2701;

/// Number of bytes overwritten at each function entry.  Four ARM64
/// instructions (16 bytes) is enough for a PC-relative branch + literal.
const PATCH_LEN: usize = 16;
/// Trampoline layout: 4 relocated prologue instructions + branch + address.
const TRAMP_LEN: usize = 32;

/// Linux/Bionic MAP_FIXED_NOREPLACE.  Defined locally so we do not depend on
/// the libc crate exposing the constant for the Android target.
const MAP_FIXED_NOREPLACE: libc::c_int = 0x10_0000;

// AArch64 encodings used for the branch stubs:
//   LDR x16, #8   -> loads the 64-bit address stored 8 bytes after itself
//   BR  x16
const LDR_X16_PC8: u32 = 0x5800_0050;
const BR_X16: u32 = 0xD61F_0200;

// Native function signatures we redirect.
type EglSwapIntervalFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type GlEnableFn = unsafe extern "C" fn(u32);
type GlHintFn = unsafe extern "C" fn(u32, u32);
type GlTexParameteriFn = unsafe extern "C" fn(u32, u32, i32);
type MallocTrimFn = unsafe extern "C" fn(usize) -> i32;

// Trampoline addresses published only after a hook is fully armed.
static ORIG_SWAP_INTERVAL: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_ENABLE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_HINT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_TEX_PARAMETERI: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// JNI entry point
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn JNI_OnLoad(vm: JavaVM, _: *mut c_void) -> jni::sys::jint {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("MaliTurbo"),
    );

    info!("JNI_OnLoad: MaliTurbo initializing");

    // A detached worker thread: never blocks JNI_OnLoad and never joins back.
    match std::thread::Builder::new()
        .name("mali-turbo".to_string())
        .spawn(move || worker(vm))
    {
        Ok(_) => info!("JNI_OnLoad: background optimizer thread spawned"),
        Err(e) => error!("JNI_OnLoad: failed to spawn optimizer thread: {}", e),
    }

    jni::sys::JNI_VERSION_1_6
}

fn worker(vm: JavaVM) {
    // 1) Install the clean, argument-filtering GPU hooks.
    unsafe { hooks::install_all() };

    // 2) Enforce the client-side options.txt values once at startup.
    enforce_options(&vm);

    // 3) Low-priority allocator maintenance every 15 seconds.
    let trim: Option<MallocTrimFn> = unsafe { resolve_malloc_trim() };
    if trim.is_none() {
        info!("malloc_trim not exported by the platform allocator; trim loop is a no-op");
    }

    let mut ticks: u32 = 0;
    loop {
        if let Some(f) = trim {
            // SAFETY: pointer came from dlsym of a real C function; calling it
            // with pad = 0 is defined by malloc_trim's contract.
            unsafe { f(0) };
        }

        // Re-apply options periodically in case the game rewrites them.
        ticks = ticks.wrapping_add(1);
        if ticks % 4 == 0 {
            enforce_options(&vm);
        }

        std::thread::sleep(Duration::from_secs(15));
    }
}

// ---------------------------------------------------------------------------
// GPU inline hooks
// ---------------------------------------------------------------------------

mod hooks {
    use super::*;

    /// Resolve and arm every hook.  Any individual failure is logged and
    /// skipped; the library keeps running with the remaining hooks.
    pub unsafe fn install_all() {
        if let Some(p) = resolve_library_symbol("libEGL.so", "eglSwapInterval") {
            let hook: EglSwapIntervalFn = hook_swap_interval;
            install_hook(
                p,
                hook as *const c_void,
                &ORIG_SWAP_INTERVAL,
                "eglSwapInterval",
            );
        } else {
            warn!("eglSwapInterval not found in libEGL.so");
        }

        if let Some(p) = resolve_library_symbol("libGLESv2.so", "glEnable") {
            let hook: GlEnableFn = hook_gl_enable;
            install_hook(p, hook as *const c_void, &ORIG_GL_ENABLE, "glEnable");
        } else {
            warn!("glEnable not found in libGLESv2.so");
        }

        if let Some(p) = resolve_library_symbol("libGLESv2.so", "glHint") {
            let hook: GlHintFn = hook_gl_hint;
            install_hook(p, hook as *const c_void, &ORIG_GL_HINT, "glHint");
        } else {
            warn!("glHint not found in libGLESv2.so");
        }

        if let Some(p) = resolve_library_symbol("libGLESv2.so", "glTexParameteri") {
            let hook: GlTexParameteriFn = hook_gl_tex_parameteri;
            install_hook(
                p,
                hook as *const c_void,
                &ORIG_GL_TEX_PARAMETERI,
                "glTexParameteri",
            );
        } else {
            warn!("glTexParameteri not found in libGLESv2.so");
        }
    }

    // -- hook bodies --------------------------------------------------------

    unsafe extern "C" fn hook_swap_interval(dpy: *mut c_void, _interval: i32) -> i32 {
        let addr = ORIG_SWAP_INTERVAL.load(Ordering::Acquire);
        if addr == 0 {
            // Not armed: fail safe with "no vsync wait" rather than recursing.
            return 0;
        }
        let original: EglSwapIntervalFn =
            core::mem::transmute::<*const c_void, EglSwapIntervalFn>(addr as *const c_void);
        original(dpy, 0)
    }

    unsafe extern "C" fn hook_gl_enable(cap: u32) {
        // Hardware MSAA wastes Mali-G52 tile-buffer bandwidth; swallow it.
        if cap == GL_MULTISAMPLE {
            return;
        }
        let addr = ORIG_GL_ENABLE.load(Ordering::Acquire);
        if addr == 0 {
            return;
        }
        let original: GlEnableFn =
            core::mem::transmute::<*const c_void, GlEnableFn>(addr as *const c_void);
        original(cap);
    }

    unsafe extern "C" fn hook_gl_hint(target: u32, mode: u32) {
        let addr = ORIG_GL_HINT.load(Ordering::Acquire);
        if addr == 0 {
            return;
        }
        let original: GlHintFn =
            core::mem::transmute::<*const c_void, GlHintFn>(addr as *const c_void);
        if target == GL_GENERATE_MIPMAP_HINT || target == GL_FRAGMENT_SHADER_DERIVATIVE_HINT {
            original(target, GL_FASTEST);
        } else {
            original(target, mode);
        }
    }

    unsafe extern "C" fn hook_gl_tex_parameteri(target: u32, pname: u32, param: i32) {
        let addr = ORIG_GL_TEX_PARAMETERI.load(Ordering::Acquire);
        if addr == 0 {
            return;
        }
        let original: GlTexParameteriFn =
            core::mem::transmute::<*const c_void, GlTexParameteriFn>(addr as *const c_void);
        let adjusted = if param as u32 == GL_LINEAR_MIPMAP_LINEAR {
            GL_LINEAR_MIPMAP_NEAREST as i32
        } else {
            param
        };
        original(target, pname, adjusted);
    }

    // -- symbol resolution --------------------------------------------------

    /// dlopen the provider (keeping it loaded) and dlsym the symbol.  No
    /// unwrap: CString::new errors and null pointers become None.
    pub unsafe fn resolve_library_symbol(library: &str, symbol: &str) -> Option<*mut c_void> {
        let lib = CString::new(library).ok()?;
        let sym = CString::new(symbol).ok()?;
        let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            warn!("dlopen({}) failed", library);
            return None;
        }
        let address = libc::dlsym(handle, sym.as_ptr());
        if address.is_null() {
            warn!("dlsym({}, {}) failed", library, symbol);
            return None;
        }
        info!("resolved {}:{} at {:#x}", library, symbol, address as usize);
        Some(address)
    }

    // -- memory helpers -----------------------------------------------------

    fn page_size() -> usize {
        let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if value > 0 {
            value as usize
        } else {
            4096
        }
    }

    /// Map one RW page as close as possible to `target` so PC-relative
    /// instructions copied from the prologue can be relocated into range.
    unsafe fn alloc_near(target: usize) -> Option<*mut u8> {
        let page = page_size();
        let base = target & !(page - 1);

        // Try progressively smaller offsets on both sides of the function.
        const STEPS: [isize; 12] = [
            0x10_0000,
            -0x10_0000,
            0x8_0000,
            -0x8_0000,
            0x4_0000,
            -0x4_0000,
            0x2_0000,
            -0x2_0000,
            0x1_0000,
            -0x1_0000,
            0x8_000,
            -0x8_000,
        ];

        for step in STEPS {
            let hint = (base as isize + step) as usize;
            if hint < page {
                continue;
            }
            let p = libc::mmap(
                hint as *mut c_void,
                page,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                -1,
                0,
            );
            if p != libc::MAP_FAILED {
                let diff = (p as i64) - (target as i64);
                if diff.abs() <= 0x10_0000 {
                    return Some(p as *mut u8);
                }
                libc::munmap(p, page);
            }
        }

        // Last resort: let the kernel choose, then verify the range.
        let p = libc::mmap(
            core::ptr::null_mut(),
            page,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if p != libc::MAP_FAILED {
            let diff = (p as i64) - (target as i64);
            if diff.abs() <= 0x10_0000 {
                return Some(p as *mut u8);
            }
            libc::munmap(p, page);
        }
        None
    }

    unsafe fn make_writable(addr: usize, len: usize) -> bool {
        let page = page_size();
        let start = addr & !(page - 1);
        let end = (addr + len + page - 1) & !(page - 1);
        let region_len = end - start;
        let ptr = start as *mut c_void;

        // Preferred: RWX (single protection change).  Fallback: RW only.
        if libc::mprotect(
            ptr,
            region_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        ) == 0
        {
            return true;
        }
        libc::mprotect(ptr, region_len, libc::PROT_READ | libc::PROT_WRITE) == 0
    }

    unsafe fn restore_exec(addr: usize, len: usize) {
        let page = page_size();
        let start = addr & !(page - 1);
        let end = (addr + len + page - 1) & !(page - 1);
        let _ = libc::mprotect(
            start as *mut c_void,
            end - start,
            libc::PROT_READ | libc::PROT_EXEC,
        );
    }

    /// Data + instruction cache maintenance for freshly written code.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn clear_cache(ptr: *mut u8, len: usize) {
        let start = (ptr as usize) & !63usize;
        let end = ((ptr as usize) + len + 63) & !63usize;
        let mut addr = start;
        while addr < end {
            core::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
            addr += 64;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        addr = start;
        while addr < end {
            core::arch::asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags));
            addr += 64;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    unsafe fn clear_cache(_ptr: *mut u8, _len: usize) {}

    fn sign_extend(value: u64, bits: u32) -> i64 {
        let shift = 64 - bits;
        ((value << shift) as i64) >> shift
    }

    /// Rewrite a PC-relative ARM64 instruction so it keeps referring to the
    /// same target after being executed from the trampoline's address.
    /// Returns None when the required displacement cannot be encoded.
    fn relocate(insn: u32, src_pc: usize, dst_pc: usize) -> Option<u32> {
        let src = src_pc as i64;
        let dst = dst_pc as i64;

        // ADRP / ADR
        let opcode = insn & 0x9F00_0000;
        if opcode == 0x9000_0000 || opcode == 0x1000_0000 {
            let is_page = opcode == 0x9000_0000;
            let immlo = ((insn >> 29) & 0x3) as u64;
            let immhi = ((insn >> 5) & 0x7FFFF) as u64;
            let imm = sign_extend((immhi << 2) | immlo, 21);
            let target = if is_page {
                (src & !0xFFF) + (imm << 12)
            } else {
                src + imm
            };
            let displacement = if is_page {
                (target - (dst & !0xFFF)) >> 12
            } else {
                target - dst
            };
            let limit = 1i64 << 20;
            if displacement <= -limit || displacement >= limit {
                return None;
            }
            let bits = (displacement as u64) & 0x1F_FFFF;
            let op_bit = if is_page { 0x8000_0000u32 } else { 0 };
            return Some(
                op_bit
                    | 0x1000_0000u32
                    | (((bits & 0x3) as u32) << 29)
                    | ((((bits >> 2) & 0x7FFFF) as u32) << 5)
                    | (insn & 0x1F),
            );
        }

        // LDR (literal)
        if (insn & 0x3B00_0000) == 0x1800_0000 {
            let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
            let imm = sign_extend(imm19, 19) * 4;
            let target = src + imm;
            let delta = target - dst;
            if delta % 4 != 0 {
                return None;
            }
            let words = delta / 4;
            let limit = 1i64 << 18;
            if words <= -limit || words >= limit {
                return None;
            }
            return Some((insn & 0xFF00_001F) | (((words as u64 & 0x7FFFF) as u32) << 5));
        }

        // B / BL
        if (insn & 0x7C00_0000) == 0x1400_0000 {
            let imm26 = (insn & 0x03FF_FFFF) as u64;
            let imm = sign_extend(imm26, 26) * 4;
            let target = src + imm;
            let delta = target - dst;
            if delta % 4 != 0 {
                return None;
            }
            let words = delta / 4;
            let limit = 1i64 << 25;
            if words <= -limit || words >= limit {
                return None;
            }
            return Some((insn & 0xFC00_0000) | ((words as u32) & 0x03FF_FFFF));
        }

        // B.cond
        if (insn & 0xFF00_0010) == 0x5400_0000 {
            let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
            let target = src + sign_extend(imm19, 19) * 4;
            let delta = target - dst;
            if delta % 4 != 0 {
                return None;
            }
            let words = delta / 4;
            let limit = 1i64 << 18;
            if words <= -limit || words >= limit {
                return None;
            }
            return Some((insn & 0xFF00_001F) | (((words as u64 & 0x7FFFF) as u32) << 5));
        }

        // CBZ / CBNZ
        if (insn & 0x7E00_0000) == 0x3400_0000 {
            let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
            let target = src + sign_extend(imm19, 19) * 4;
            let delta = target - dst;
            if delta % 4 != 0 {
                return None;
            }
            let words = delta / 4;
            let limit = 1i64 << 18;
            if words <= -limit || words >= limit {
                return None;
            }
            return Some((insn & 0xFE00_001F) | (((words as u64 & 0x7FFFF) as u32) << 5));
        }

        // TBZ / TBNZ
        if (insn & 0x7E00_0000) == 0x3600_0000 {
            let imm14 = ((insn >> 5) & 0x3FFF) as u64;
            let target = src + sign_extend(imm14, 14) * 4;
            let delta = target - dst;
            if delta % 4 != 0 {
                return None;
            }
            let words = delta / 4;
            let limit = 1i64 << 13;
            if words <= -limit || words >= limit {
                return None;
            }
            return Some((insn & 0xFE00_001F) | (((words as u64 & 0x3FFF) as u32) << 5));
        }

        // Not PC-relative: copy verbatim.
        Some(insn)
    }

    /// Patch one function entry with a branch to `hook`.  The original first
    /// four instructions are relocated into a nearby executable trampoline
    /// that jumps back to `target + PATCH_LEN`, so the original implementation
    /// still executes normally after our argument filtering.
    pub unsafe fn install_hook(
        target: *mut c_void,
        hook: *const c_void,
        slot: &AtomicUsize,
        name: &str,
    ) {
        if target.is_null() || hook.is_null() {
            warn!("{}: null target or hook, skipping", name);
            return;
        }

        let target_addr = target as usize;
        let page = page_size();

        // Snapshot the original prologue before touching the page.
        let mut original = [0u8; PATCH_LEN];
        core::ptr::copy_nonoverlapping(
            target_addr as *const u8,
            original.as_mut_ptr(),
            PATCH_LEN,
        );

        let mut instructions = [0u32; 4];
        for i in 0..4 {
            let mut word = [0u8; 4];
            word.copy_from_slice(&original[i * 4..i * 4 + 4]);
            instructions[i] = u32::from_le_bytes(word);
        }

        let trampoline = match alloc_near(target_addr) {
            Some(p) => p,
            None => {
                warn!("{}: could not allocate trampoline near target, skipping", name);
                return;
            }
        };
        let trampoline_addr = trampoline as usize;

        let mut trampoline_code = [0u8; TRAMP_LEN];
        for i in 0..4 {
            match relocate(
                instructions[i],
                target_addr + i * 4,
                trampoline_addr + i * 4,
            ) {
                Some(relocated) => {
                    trampoline_code[i * 4..i * 4 + 4].copy_from_slice(&relocated.to_le_bytes());
                }
                None => {
                    libc::munmap(trampoline as *mut c_void, page);
                    warn!("{}: prologue instruction {} not relocatable, skipping", name, i);
                    return;
                }
            }
        }
        trampoline_code[16..20].copy_from_slice(&LDR_X16_PC8.to_le_bytes());
        trampoline_code[20..24].copy_from_slice(&BR_X16.to_le_bytes());
        trampoline_code[24..32].copy_from_slice(&((target_addr + PATCH_LEN) as u64).to_le_bytes());

        core::ptr::copy_nonoverlapping(trampoline_code.as_ptr(), trampoline, TRAMP_LEN);
        clear_cache(trampoline, TRAMP_LEN);
        let _ = libc::mprotect(
            (trampoline_addr & !(page - 1)) as *mut c_void,
            page,
            libc::PROT_READ | libc::PROT_EXEC,
        );

        // Build and install the entry stub.
        let mut patch = [0u8; PATCH_LEN];
        patch[0..4].copy_from_slice(&LDR_X16_PC8.to_le_bytes());
        patch[4..8].copy_from_slice(&BR_X16.to_le_bytes());
        patch[8..16].copy_from_slice(&(hook as usize as u64).to_le_bytes());

        if !make_writable(target_addr, PATCH_LEN) {
            libc::munmap(trampoline as *mut c_void, page);
            warn!("{}: mprotect failed, skipping", name);
            return;
        }
        core::ptr::copy_nonoverlapping(patch.as_ptr(), target_addr as *mut u8, PATCH_LEN);
        clear_cache(target_addr as *mut u8, PATCH_LEN);
        restore_exec(target_addr, PATCH_LEN);

        slot.store(trampoline_addr, Ordering::Release);
        info!("{}: hook installed at {:#x}", name, target_addr);
    }
}

unsafe fn resolve_malloc_trim() -> Option<MallocTrimFn> {
    let sym = CString::new("malloc_trim").ok()?;
    let address = libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr());
    if address.is_null() {
        return None;
    }
    Some(core::mem::transmute::<*mut c_void, MallocTrimFn>(address))
}

// ---------------------------------------------------------------------------
// options.txt enforcement (via the Android Application context)
// ---------------------------------------------------------------------------

fn enforce_options(vm: &JavaVM) {
    // Scoped attach: detaches on drop, so local references never accumulate.
    let mut env = match vm.attach_current_thread() {
        Ok(e) => e,
        Err(_) => {
            warn!("options: could not attach thread to JVM");
            return;
        }
    };
    let _ = env.exception_clear();

    let external_dir = match application_external_files_dir(&mut env) {
        Some(path) => path,
        None => {
            warn!("options: could not resolve Application.getExternalFilesDir");
            return;
        }
    };

    let mut candidates: Vec<String> = Vec::with_capacity(6);

    if let Some(pkg) = package_from_path(&external_dir) {
        let base = format!("/storage/emulated/0/Android/data/{}/files", pkg);
        candidates.push(format!(
            "{}/shared/external/games/com.mojang/minecraftpe/options.txt",
            base
        ));
        candidates.push(format!(
            "{}/games/com.mojang/minecraftpe/options.txt",
            base
        ));
        candidates.push(format!(
            "{}/shared/external/games/com.mojang/minecraftpe/options.txt",
            external_dir
        ));
        candidates.push(format!(
            "{}/games/com.mojang/minecraftpe/options.txt",
            external_dir
        ));
    }
    candidates.push("/sdcard/games/com.mojang/minecraftpe/options.txt".to_string());
    candidates.push(
        "/storage/emulated/0/games/com.mojang/minecraftpe/options.txt".to_string(),
    );

    for path in &candidates {
        match std::fs::metadata(path) {
            Ok(meta) if meta.is_file() => {
                match apply_options(path) {
                    Ok(changed) => {
                        if changed {
                            info!("options: updated {}", path);
                        } else {
                            info!("options: already correct in {}", path);
                        }
                    }
                    Err(e) => warn!("options: failed to update {}: {}", path, e),
                }
                return;
            }
            _ => continue,
        }
    }
    warn!("options: no options.txt found in any known location");
}

/// ActivityThread -> Application -> getExternalFilesDir(null) -> absolute path.
fn application_external_files_dir(env: &mut jni::JNIEnv) -> Option<String> {
    let app = env
        .call_static_method(
            "android/app/ActivityThread",
            "currentApplication",
            "()Landroid/app/Application;",
            &[],
        )
        .ok()?
        .l()
        .ok()?;
    if app.is_null() {
        return None;
    }

    let null_object = JObject::null();
    let null_argument = JValue::Object(&null_object);
    let file = env
        .call_method(
            &app,
            "getExternalFilesDir",
            "(Ljava/lang/String;)Ljava/io/File;",
            &[null_argument],
        )
        .ok()?
        .l()
        .ok()?;
    if file.is_null() {
        return None;
    }

    let path_object = env
        .call_method(&file, "getAbsolutePath", "()Ljava/lang/String;", &[])
        .ok()?
        .l()
        .ok()?;
    if path_object.is_null() {
        return None;
    }

    let java_string = JString::from(path_object);
    let java_str = env.get_string(&java_string).ok()?;
    let rust_string: String = java_str.into();
    if rust_string.is_empty() {
        None
    } else {
        Some(rust_string)
    }
}

fn package_from_path(path: &str) -> Option<&str> {
    const MARKER: &str = "/Android/data/";
    let start = path.find(MARKER)? + MARKER.len();
    let rest = &path[start..];
    let end = rest.find('/')?;
    if end == 0 {
        None
    } else {
        Some(&rest[..end])
    }
}

fn apply_options(path: &str) -> std::io::Result<bool> {
    let bytes = std::fs::read(path)?;
    let content = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<String> = content.lines().map(|line| line.to_string()).collect();

    const ENTRIES: [(&str, &str); 5] = [
        ("gfx_vsync", "0"),
        ("gfx_max_framerate", "0"),
        ("gfx_msaa", "1"),
        ("gfx_texel_aa", "0"),
        ("dev_disable_client_blob_cache", "1"),
    ];

    let mut changed = false;
    for (key, value) in ENTRIES {
        let wanted = format!("{}:{}", key, value);
        let prefix = format!("{}:", key);
        let mut found = false;
        for line in lines.iter_mut() {
            if line.trim_start().starts_with(prefix.as_str()) {
                if line.trim_end() != wanted.as_str() {
                    *line = wanted.clone();
                    changed = true;
                }
                found = true;
                break;
            }
        }
        if !found {
            lines.push(wanted);
            changed = true;
        }
    }

    if !changed {
        return Ok(false);
    }

    let mut output = String::with_capacity(content.len() + 128);
    for line in &lines {
        output.push_str(line);
        output.push('\n');
    }

    // Write-then-rename keeps options.txt from being observed half-written.
    let temporary = format!("{}.mali_turbo.tmp", path);
    std::fs::write(&temporary, output.as_bytes())?;
    match std::fs::rename(&temporary, path) {
        Ok(()) => Ok(true),
        Err(_) => {
            // Some FUSE layers reject rename; fall back to an in-place write.
            let _ = std::fs::remove_file(&temporary);
            std::fs::write(path, output.as_bytes())?;
            Ok(true)
        }
    }
}
