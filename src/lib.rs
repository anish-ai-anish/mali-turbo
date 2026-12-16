//! MaliTurbo - a client-side GPU / memory optimizer for Minecraft Bedrock on
//! Android (arm64-v8a), loaded by LeviLauncher into libminecraftpe.so.
//!
//! IMPORTANT: this version never patches code pages.  It only rewrites the
//! GOT/PLT entries inside libminecraftpe.so itself, so the system libraries
//! (/system/lib64/libEGL.so and /system/lib64/libGLESv2.so) are never made
//! writable and Android 10's W^X / RELRO protections are respected.
//!
//! Design rules:
//!   * Zero gameplay / packet hooks.  Only rendering and allocator behaviour.
//!   * Zero panics and zero unwrap/expect anywhere on an FFI boundary.
//!   * Any failure degrades gracefully and is logged under tag "MaliTurbo".

use jni::objects::{JObject, JString, JValue};
use jni::JavaVM;
use log::{error, info, warn};
use std::cell::Cell;
use std::ffi::{c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

// One-shot big-core pinning flag, tracked per thread as required.
thread_local! {
    static PINNED: Cell<bool> = const { Cell::new(false) };
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const GL_MULTISAMPLE: u32 = 0x809D;
const GL_FASTEST: u32 = 0x1101;
const GL_GENERATE_MIPMAP_HINT: u32 = 0x8192;
const GL_FRAGMENT_SHADER_DERIVATIVE_HINT: u32 = 0x8B8B;
const GL_LINEAR_MIPMAP_LINEAR: u32 = 0x2703;
const GL_LINEAR_MIPMAP_NEAREST: u32 = 0x2701;
const GL_DITHER: u32 = 0x0BD0;
const GL_TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FE;

// Framebuffer invalidation enums (zero visual loss on tile-based Mali GPUs).
const GL_DEPTH_BUFFER_BIT: u32 = 0x0100;
const GL_STENCIL_BUFFER_BIT: u32 = 0x0400;
const GL_DRAW_FRAMEBUFFER_BINDING: u32 = 0x8CA6;
const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_DEPTH_ATTACHMENT: u32 = 0x8D00;
const GL_STENCIL_ATTACHMENT: u32 = 0x8D20;

// Threshold-based RAM guard.
const MEM_AVAILABLE_THRESHOLD_KB: u64 = 650_000;
const MALLOC_TRIM_PAD: usize = 4 * 1024 * 1024;

// ELF64 layouts.  libc on Android does not export Dyn/Rela/Sym, so they are
// declared locally with the exact System V ABI layouts.
#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Dyn {
    d_tag: i64,
    d_un: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Rela {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Sym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

// ELF constants used for the in-memory GOT walk.
const PT_DYNAMIC: u32 = 2;
const DT_NULL: i64 = 0;
const DT_PLTRELSZ: i64 = 2;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_STRSZ: i64 = 10;
const DT_JMPREL: i64 = 23;

// AArch64 relocation types.
const R_AARCH64_JUMP_SLOT: u64 = 1024;
const R_AARCH64_GLOB_DAT: u64 = 1025;

// Native signatures of the functions we redirect.
type EglSwapIntervalFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type EglSwapBuffersFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type GlEnableFn = unsafe extern "C" fn(u32);
type GlHintFn = unsafe extern "C" fn(u32, u32);
type GlClearFn = unsafe extern "C" fn(u32);
type GlTexParameteriFn = unsafe extern "C" fn(u32, u32, i32);
type GlTexSubImage2DFn = unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void);
type GlBufferSubDataFn = unsafe extern "C" fn(u32, isize, isize, *const c_void);
type GlInvalidateFramebufferFn = unsafe extern "C" fn(u32, i32, *const u32);
type GlGetIntegervFn = unsafe extern "C" fn(u32, *mut i32);
type MallocTrimFn = unsafe extern "C" fn(usize) -> i32;

// Real (pre-hook) implementations, published only once a GOT slot is armed.
static ORIG_SWAP_INTERVAL: AtomicUsize = AtomicUsize::new(0);
static ORIG_SWAP_BUFFERS: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_ENABLE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_HINT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_CLEAR: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_TEX_PARAMETERI: AtomicUsize = AtomicUsize::new(0);
static ORIG_TEX_SUB_IMAGE_2D: AtomicUsize = AtomicUsize::new(0);
static ORIG_BUFFER_SUB_DATA: AtomicUsize = AtomicUsize::new(0);
static GL_INVALIDATE_FRAMEBUFFER: AtomicUsize = AtomicUsize::new(0);
static GL_GET_INTEGERV: AtomicUsize = AtomicUsize::new(0);
static LAST_SWAP_DISPLAY: AtomicUsize = AtomicUsize::new(0);
static PINNING_LOGGED: AtomicBool = AtomicBool::new(false);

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

    info!("JNI_OnLoad: MaliTurbo v3 initializing (GOT/PLT mode, big-core pinning)");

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
    // 1) Wait for libminecraftpe.so, then redirect only its GOT entries.
    install_got_hooks();

    // 2) Enforce the client-side options.txt values once at startup.
    enforce_options(&vm);

    // 3) Threshold-based allocator maintenance (checked every 30 seconds).
    let trim: Option<MallocTrimFn> = unsafe { resolve_malloc_trim() };
    if trim.is_none() {
        info!("malloc_trim not exported by the platform allocator; RAM guard is a no-op");
    }

    let mut ticks: u32 = 0;
    loop {
        ticks = ticks.wrapping_add(1);

        // Every 30 seconds: trim only when available RAM is genuinely low,
        // avoiding the periodic kswapd/ZRAM hitches of unconditional trims.
        if ticks % 2 == 0 {
            if let (Some(f), Some(available)) = (trim, mem_available_kb()) {
                if available < MEM_AVAILABLE_THRESHOLD_KB {
                    unsafe { f(MALLOC_TRIM_PAD) };
                    info!(
                        "RAM guard: MemAvailable {} kB below threshold, malloc_trim({})",
                        available, MALLOC_TRIM_PAD
                    );
                }
            }
        }

        // Re-apply options periodically in case the game rewrites them.
        if ticks % 4 == 0 {
            enforce_options(&vm);
        }

        std::thread::sleep(Duration::from_secs(15));
    }
}

// ---------------------------------------------------------------------------
// Hook bodies (identical filtering logic, now reached through the GOT)
// ---------------------------------------------------------------------------

unsafe extern "C" fn hook_swap_interval(dpy: *mut c_void, _interval: i32) -> i32 {
    let addr = ORIG_SWAP_INTERVAL.load(Ordering::Acquire);
    if addr == 0 {
        return 0; // not armed: fail safe, never recurse through the GOT
    }
    let original: EglSwapIntervalFn =
        core::mem::transmute::<*const c_void, EglSwapIntervalFn>(addr as *const c_void);
    original(dpy, 0)
}

unsafe extern "C" fn hook_gl_enable(cap: u32) {
    if cap == GL_MULTISAMPLE || cap == GL_DITHER {
        return; // MSAA and dithering waste tile-buffer bandwidth; no visual loss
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
    } else if pname == GL_TEXTURE_MAX_ANISOTROPY_EXT && param > 1 {
        1
    } else {
        param
    };
    original(target, pname, adjusted);
}

/// Pin the calling render thread to the Helio G80 Cortex-A75 big cores
/// (CPU 6 and 7), clamped to the number of CPUs the kernel reports.
unsafe fn pin_current_thread_to_big_cores() {
    let configured = libc::sysconf(libc::_SC_NPROCESSORS_CONF);
    if configured <= 0 {
        return;
    }
    let maximum = configured as usize;
    let mut set: libc::cpu_set_t = core::mem::zeroed();
    let mut selected = false;
    for cpu in [6usize, 7usize] {
        if cpu < maximum {
            libc::CPU_SET(cpu, &mut set);
            selected = true;
        }
    }
    if !selected {
        return;
    }
    let set_size = core::mem::size_of::<libc::cpu_set_t>();
    if libc::sched_setaffinity(0, set_size, &set) != 0 {
        warn!("sched_setaffinity to big cores failed");
    }
    if libc::setpriority(libc::PRIO_PROCESS, 0, -8) != 0 {
        // Negative nice requires CAP_SYS_NICE; failure is harmless.
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 0);
    }
    if !PINNING_LOGGED.swap(true, Ordering::AcqRel) {
        info!("Pinned render thread to Cortex-A75 big cores");
    }
}

/// eglSwapBuffers: one-time big-core pin + per-display VSync enforcement.
unsafe extern "C" fn hook_swap_buffers(dpy: *mut c_void, surface: *mut c_void) -> i32 {
    PINNED.with(|pinned| {
        if !pinned.get() {
            pinned.set(true);
            pin_current_thread_to_big_cores();
        }
    });

    // Surface recreation can silently restore VSync to 1; re-enforce 0 once
    // for every distinct EGLDisplay we observe.
    let display = dpy as usize;
    if display != 0 && LAST_SWAP_DISPLAY.load(Ordering::Acquire) != display {
        let interval_address = ORIG_SWAP_INTERVAL.load(Ordering::Acquire);
        if interval_address != 0 {
            let swap_interval: EglSwapIntervalFn = core::mem::transmute::<*const c_void, EglSwapIntervalFn>(
                interval_address as *const c_void,
            );
            swap_interval(dpy, 0);
            LAST_SWAP_DISPLAY.store(display, Ordering::Release);
        }
    }

    let addr = ORIG_SWAP_BUFFERS.load(Ordering::Acquire);
    if addr == 0 {
        return 0;
    }
    let original: EglSwapBuffersFn =
        core::mem::transmute::<*const c_void, EglSwapBuffersFn>(addr as *const c_void);
    original(dpy, surface)
}

/// glClear: tell the tile-based Mali-G52 to discard offscreen depth/stencil
/// tile memory instead of writing it out to LPDDR4X.  Pixel output is
/// unchanged because the buffer is cleared immediately afterwards.
unsafe extern "C" fn hook_gl_clear(mask: u32) {
    if mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT) != 0 {
        let get_address = GL_GET_INTEGERV.load(Ordering::Acquire);
        let invalidate_address = GL_INVALIDATE_FRAMEBUFFER.load(Ordering::Acquire);
        if get_address != 0 && invalidate_address != 0 {
            let get_integerv: GlGetIntegervFn =
                core::mem::transmute::<*const c_void, GlGetIntegervFn>(get_address as *const c_void);
            let mut bound_framebuffer: i32 = 0;
            get_integerv(GL_DRAW_FRAMEBUFFER_BINDING, &mut bound_framebuffer);
            if bound_framebuffer != 0 {
                let invalidate: GlInvalidateFramebufferFn =
                    core::mem::transmute::<*const c_void, GlInvalidateFramebufferFn>(
                        invalidate_address as *const c_void,
                    );
                let mut attachments = [0u32; 2];
                let mut count: i32 = 0;
                if mask & GL_DEPTH_BUFFER_BIT != 0 {
                    attachments[count as usize] = GL_DEPTH_ATTACHMENT;
                    count += 1;
                }
                if mask & GL_STENCIL_BUFFER_BIT != 0 {
                    attachments[count as usize] = GL_STENCIL_ATTACHMENT;
                    count += 1;
                }
                invalidate(GL_FRAMEBUFFER, count, attachments.as_ptr());
            }
        }
    }

    let addr = ORIG_GL_CLEAR.load(Ordering::Acquire);
    if addr == 0 {
        return;
    }
    let original: GlClearFn =
        core::mem::transmute::<*const c_void, GlClearFn>(addr as *const c_void);
    original(mask);
}

/// Pass-through hooks for the upload path: present in the GOT so the whole
/// chunk-upload path is redirected through libminecraftpe.so only.
unsafe extern "C" fn hook_tex_sub_image_2d(
    target: u32,
    level: i32,
    x_offset: i32,
    y_offset: i32,
    width: i32,
    height: i32,
    format: u32,
    kind: u32,
    pixels: *const c_void,
) {
    let addr = ORIG_TEX_SUB_IMAGE_2D.load(Ordering::Acquire);
    if addr == 0 {
        return;
    }
    let original: GlTexSubImage2DFn =
        core::mem::transmute::<*const c_void, GlTexSubImage2DFn>(addr as *const c_void);
    original(target, level, x_offset, y_offset, width, height, format, kind, pixels);
}

unsafe extern "C" fn hook_buffer_sub_data(
    target: u32,
    offset: isize,
    size: isize,
    data: *const c_void,
) {
    let addr = ORIG_BUFFER_SUB_DATA.load(Ordering::Acquire);
    if addr == 0 {
        return;
    }
    let original: GlBufferSubDataFn =
        core::mem::transmute::<*const c_void, GlBufferSubDataFn>(addr as *const c_void);
    original(target, offset, size, data);
}

/// Read `MemAvailable:` from /proc/meminfo in kB.
fn mem_available_kb() -> Option<u64> {
    let bytes = std::fs::read("/proc/meminfo").ok()?;
    let text = String::from_utf8_lossy(&bytes);
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Library discovery
// ---------------------------------------------------------------------------

fn is_minecraft_mapped() -> bool {
    match std::fs::read("/proc/self/maps") {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            text.contains("libminecraftpe.so")
        }
        Err(_) => false,
    }
}

/// Poll /proc/self/maps every 200 ms for at most 15 seconds.
fn wait_for_minecraft_library() -> bool {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if is_minecraft_mapped() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

struct ModuleInfo {
    base: usize,
    phdr: *const libc::Elf64_Phdr,
    phnum: usize,
    end: usize,
    found: bool,
}

unsafe extern "C" fn phdr_callback(
    info: *mut libc::dl_phdr_info,
    _size: usize,
    data: *mut c_void,
) -> c_int {
    if data.is_null() || info.is_null() {
        return 0;
    }
    let out = &mut *(data as *mut ModuleInfo);
    let name_ptr = (*info).dlpi_name;
    if name_ptr.is_null() {
        return 0;
    }
    let name = CStr::from_ptr(name_ptr).to_bytes();
    let needle = b"libminecraftpe.so";
    if !name.windows(needle.len()).any(|window| window == needle) {
        return 0;
    }

    let base = (*info).dlpi_addr as usize;
    let phdr = (*info).dlpi_phdr as *const libc::Elf64_Phdr;
    let phnum = (*info).dlpi_phnum as usize;
    let mut end = base;
    for i in 0..phnum {
        let segment = *phdr.add(i);
        let segment_end = base
            .saturating_add(segment.p_vaddr as usize)
            .saturating_add(segment.p_memsz as usize);
        if segment_end > end {
            end = segment_end;
        }
    }

    out.base = base;
    out.phdr = phdr;
    out.phnum = phnum;
    out.end = end;
    out.found = true;
    1 // stop iterating
}

fn locate_module() -> Option<ModuleInfo> {
    let mut info = ModuleInfo {
        base: 0,
        phdr: core::ptr::null(),
        phnum: 0,
        end: 0,
        found: false,
    };
    unsafe {
        libc::dl_iterate_phdr(
            Some(phdr_callback),
            &mut info as *mut ModuleInfo as *mut c_void,
        );
    }
    if info.found && !info.phdr.is_null() && info.end > info.base {
        Some(info)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// ELF dynamic / relocation parsing and GOT patching
// ---------------------------------------------------------------------------

struct DynamicInfo {
    jmprel: usize,
    pltrelsz: usize,
    rela: usize,
    relasz: usize,
    symtab: usize,
    strtab: usize,
    strsz: usize,
}

/// A dynamic-section address may already be relocated by the loader, or may
/// still be a link-time vaddr.  Accept either form.
fn runtime_address(value: u64, base: usize, end: usize) -> usize {
    let raw = value as usize;
    if raw >= base && raw < end {
        raw
    } else {
        base.wrapping_add(raw)
    }
}

unsafe fn read_dynamic(module: &ModuleInfo) -> Option<DynamicInfo> {
    for i in 0..module.phnum {
        let segment = *module.phdr.add(i);
        if segment.p_type != PT_DYNAMIC {
            continue;
        }
        let dynamic = (module.base + segment.p_vaddr as usize) as *const Elf64Dyn;
        let count = segment.p_memsz as usize / core::mem::size_of::<Elf64Dyn>();

        let mut info = DynamicInfo {
            jmprel: 0,
            pltrelsz: 0,
            rela: 0,
            relasz: 0,
            symtab: 0,
            strtab: 0,
            strsz: 0,
        };
        for j in 0..count {
            let entry = *dynamic.add(j);
            if entry.d_tag == DT_NULL {
                break;
            }
            let value = entry.d_un;
            match entry.d_tag {
                DT_JMPREL => info.jmprel = runtime_address(value, module.base, module.end),
                DT_PLTRELSZ => info.pltrelsz = value as usize,
                DT_RELA => info.rela = runtime_address(value, module.base, module.end),
                DT_RELASZ => info.relasz = value as usize,
                DT_SYMTAB => info.symtab = runtime_address(value, module.base, module.end),
                DT_STRTAB => info.strtab = runtime_address(value, module.base, module.end),
                DT_STRSZ => info.strsz = value as usize,
                _ => {}
            }
        }
        if info.symtab != 0 && info.strtab != 0 && info.strsz != 0 {
            return Some(info);
        }
        return None;
    }
    None
}

fn page_size() -> usize {
    let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if value > 0 {
        value as usize
    } else {
        4096
    }
}

/// Replace one GOT entry.  Only the data page belonging to libminecraftpe.so
/// is made writable; no executable code page is ever touched.
unsafe fn patch_got_slot(
    slot: usize,
    original: *mut c_void,
    hook: *const c_void,
    target: &AtomicUsize,
    label: &str,
) {
    if target.load(Ordering::Acquire) == 0 && !original.is_null() {
        target.store(original as usize, Ordering::Release);
    }

    let page = page_size();
    let page_start = slot & !(page - 1);
    if libc::mprotect(
        page_start as *mut c_void,
        page,
        libc::PROT_READ | libc::PROT_WRITE,
    ) != 0
    {
        warn!("{}: mprotect(GOT page) failed, skipping slot {:#x}", label, slot);
        return;
    }

    core::ptr::write_volatile(slot as *mut *mut c_void, hook as *mut c_void);

    // GOT is data; restore a non-writable mapping.
    let _ = libc::mprotect(page_start as *mut c_void, page, libc::PROT_READ);
    info!("{}: GOT slot {:#x} -> hook {:#x}", label, slot, hook as usize);
}

unsafe fn resolve_symbol_fallback(name: &str) -> *mut c_void {
    let symbol = match CString::new(name) {
        Ok(s) => s,
        Err(_) => return core::ptr::null_mut(),
    };
    libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr())
}

/// dlopen a provider (kept loaded) and dlsym one symbol from it.  Used only
/// for read-only helper resolution; system code pages are never written.
unsafe fn resolve_library_symbol(library: &str, symbol: &str) -> Option<*mut c_void> {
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

unsafe fn scan_relocations(
    module: &ModuleInfo,
    dynamic: &DynamicInfo,
    table_address: usize,
    table_size: usize,
) {
    if table_address == 0 || table_size == 0 {
        return;
    }
    let entry_size = core::mem::size_of::<Elf64Rela>();
    let count = table_size / entry_size;
    let relocations = table_address as *const Elf64Rela;
    let symbols = dynamic.symtab as *const Elf64Sym;
    let strings = dynamic.strtab as *const u8;

    for i in 0..count {
        let relocation = *relocations.add(i);
        let reloc_type = relocation.r_info & 0xFFFF_FFFF;
        if reloc_type != R_AARCH64_JUMP_SLOT && reloc_type != R_AARCH64_GLOB_DAT {
            continue;
        }

        let symbol_index = (relocation.r_info >> 32) as usize;
        // Sanity bound: avoids dereferencing a malformed symbol index.
        if symbol_index == 0 || symbol_index > (1 << 20) {
            continue;
        }
        let symbol = *symbols.add(symbol_index);
        let name_offset = symbol.st_name as usize;
        if name_offset >= dynamic.strsz {
            continue;
        }
        let available = dynamic.strsz - name_offset;
        let raw_name = core::slice::from_raw_parts(strings.add(name_offset), available);
        let name_length = match raw_name.iter().position(|byte| *byte == 0) {
            Some(length) => length,
            None => continue,
        };
        let name = &raw_name[..name_length];

        let (name_bytes, hook_address, atomic, label): (
            &[u8],
            *const c_void,
            &AtomicUsize,
            &str,
        ) = match name {
            b"eglSwapInterval" => (
                b"eglSwapInterval",
                hook_swap_interval as *const c_void,
                &ORIG_SWAP_INTERVAL,
                "eglSwapInterval",
            ),
            b"glEnable" => (
                b"glEnable",
                hook_gl_enable as *const c_void,
                &ORIG_GL_ENABLE,
                "glEnable",
            ),
            b"glHint" => (
                b"glHint",
                hook_gl_hint as *const c_void,
                &ORIG_GL_HINT,
                "glHint",
            ),
            b"glTexParameteri" => (
                b"glTexParameteri",
                hook_gl_tex_parameteri as *const c_void,
                &ORIG_GL_TEX_PARAMETERI,
                "glTexParameteri",
            ),
            b"eglSwapBuffers" => (
                b"eglSwapBuffers",
                hook_swap_buffers as *const c_void,
                &ORIG_SWAP_BUFFERS,
                "eglSwapBuffers",
            ),
            b"glClear" => (
                b"glClear",
                hook_gl_clear as *const c_void,
                &ORIG_GL_CLEAR,
                "glClear",
            ),
            b"glTexSubImage2D" => (
                b"glTexSubImage2D",
                hook_tex_sub_image_2d as *const c_void,
                &ORIG_TEX_SUB_IMAGE_2D,
                "glTexSubImage2D",
            ),
            b"glBufferSubData" => (
                b"glBufferSubData",
                hook_buffer_sub_data as *const c_void,
                &ORIG_BUFFER_SUB_DATA,
                "glBufferSubData",
            ),
            _ => continue,
        };

        let slot = module.base.wrapping_add(relocation.r_offset as usize);
        if slot < module.base || slot + 8 > module.end {
            continue;
        }

        // Read the pointer currently stored in the GOT entry.  With lazy
        // binding this can be a PLT resolver stub inside libminecraftpe.so;
        // in that case resolve the real function first so the hook never
        // calls the resolver and overwrites its own patched GOT entry.
        let mut original = core::ptr::read_volatile(slot as *const *mut c_void);
        let original_address = original as usize;
        if original_address >= module.base && original_address < module.end {
            let resolved = resolve_symbol_fallback(
                core::str::from_utf8(name_bytes).unwrap_or(label),
            );
            if !resolved.is_null() {
                original = resolved;
            }
        }
        if original.is_null() {
            warn!("{}: GOT slot {:#x} holds null, skipping", label, slot);
            continue;
        }

        info!(
            "{}: reloc type {} GOT {:#x} original {:#x}",
            label, reloc_type, slot, original as usize
        );
        patch_got_slot(slot, original, hook_address, atomic, label);
    }
}

fn install_got_hooks() {
    if !wait_for_minecraft_library() {
        warn!("libminecraftpe.so was not mapped within 15 seconds; GOT hooks skipped");
        return;
    }

    let module = match locate_module() {
        Some(m) => m,
        None => {
            warn!("dl_iterate_phdr did not report libminecraftpe.so; GOT hooks skipped");
            return;
        }
    };
    info!(
        "libminecraftpe.so base {:#x}, end {:#x}, phdr count {}",
        module.base, module.end, module.phnum
    );

    let dynamic = unsafe {
        match read_dynamic(&module) {
            Some(d) => d,
            None => {
                warn!("could not parse PT_DYNAMIC of libminecraftpe.so; GOT hooks skipped");
                return;
            }
        }
    };

    // Resolve the two helper GL entry points used by the zero-visual-loss
    // framebuffer invalidation path.  dlsym only: no system code page is
    // ever written to.
    unsafe {
        if let Some(address) = resolve_library_symbol("libGLESv2.so", "glInvalidateFramebuffer") {
            GL_INVALIDATE_FRAMEBUFFER.store(address as usize, Ordering::Release);
        } else {
            warn!("glInvalidateFramebuffer unavailable; framebuffer invalidation disabled");
        }
        if let Some(address) = resolve_library_symbol("libGLESv2.so", "glGetIntegerv") {
            GL_GET_INTEGERV.store(address as usize, Ordering::Release);
        } else {
            warn!("glGetIntegerv unavailable; framebuffer invalidation disabled");
        }
    }

    // DT_JMPREL holds PLT (JUMP_SLOT) entries; DT_RELA also carries GLOB_DAT
    // entries.  Scan both so either relocation style is covered.
    unsafe {
        scan_relocations(&module, &dynamic, dynamic.jmprel, dynamic.pltrelsz);
        scan_relocations(&module, &dynamic, dynamic.rela, dynamic.relasz);
    }
}

unsafe fn resolve_malloc_trim() -> Option<MallocTrimFn> {
    let symbol = CString::new("malloc_trim").ok()?;
    let address = libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr());
    if address.is_null() {
        return None;
    }
    Some(core::mem::transmute::<*mut c_void, MallocTrimFn>(address))
}

// ---------------------------------------------------------------------------
// options.txt enforcement (via the Android Application context)
// ---------------------------------------------------------------------------

fn enforce_options(vm: &JavaVM) {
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
    candidates.push("/storage/emulated/0/games/com.mojang/minecraftpe/options.txt".to_string());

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

    let temporary = format!("{}.mali_turbo.tmp", path);
    std::fs::write(&temporary, output.as_bytes())?;
    match std::fs::rename(&temporary, path) {
        Ok(()) => Ok(true),
        Err(_) => {
            let _ = std::fs::remove_file(&temporary);
            std::fs::write(path, output.as_bytes())?;
            Ok(true)
        }
    }
}
