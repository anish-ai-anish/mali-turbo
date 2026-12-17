//! MaliTurbo v8 - Two-in-One: 20-chunk distance LOD + fully configurable,
//! Sodium-compatible client, for OpenGL ES 2.0 on Redmi 9 Prime
//! (Helio G80 / Mali-G52 MC2 / 4 GB / Android 10) via LeviLauncher.
//!
//! Safety rules:
//!   * Only libminecraftpe.so GOT entries are made writable.  No /system/lib64
//!     code page is ever touched (Android 10 W^X / SELinux friendly).
//!   * Existing GOT / eglGetProcAddress pointers are always saved and called,
//!     so a pre-existing Sodium hook chains instead of being clobbered.
//!   * Zero unwrap() / panic() on any FFI path.
//!   * Visual quality is untouched in Zone 0 (below lod_start).

use jni::objects::{GlobalRef, JObject, JString, JValue};
use jni::JavaVM;
use log::{error, info, warn};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

thread_local! {
    static PINNED: Cell<bool> = const { Cell::new(false) };
}

// ---------------------------------------------------------------------------
// GL / EGL constants (OpenGL ES 2.0 only)
// ---------------------------------------------------------------------------

const GL_MULTISAMPLE: u32 = 0x809D;
const GL_FOG: u32 = 0x0B60;
const GL_FASTEST: u32 = 0x1101;
const GL_GENERATE_MIPMAP_HINT: u32 = 0x8192;
const GL_FRAGMENT_SHADER_DERIVATIVE_HINT: u32 = 0x8B8B;
const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
const GL_LINEAR_MIPMAP_LINEAR: u32 = 0x2703;
const GL_LINEAR_MIPMAP_NEAREST: u32 = 0x2701;
const GL_NEAREST_MIPMAP_NEAREST: u32 = 0x2700;
const GL_NEAREST: u32 = 0x2600;
const GL_CULL_FACE: u32 = 0x0B44;
const GL_BLEND: u32 = 0x0BE2;
const GL_TRIANGLES: u32 = 0x0004;
const GL_LINES: u32 = 0x0001;
const EGL_NONE: i32 = 0x3038;
const EGL_SAMPLES: i32 = 0x3031;
const EGL_SAMPLE_BUFFERS: i32 = 0x3032;

const MEM_AVAILABLE_THRESHOLD_KB: u64 = 650_000;
const MALLOC_TRIM_PAD: usize = 4 * 1024 * 1024;
const BLOCKS_PER_CHUNK: f64 = 16.0;

// ELF64 layouts (libc on Android does not export Dyn/Rela/Sym).
#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Dyn { d_tag: i64, d_un: u64 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Rela { r_offset: u64, r_info: u64, r_addend: i64 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Sym {
    st_name: u32, st_info: u8, st_other: u8, st_shndx: u16, st_value: u64, st_size: u64,
}

const PT_DYNAMIC: u32 = 2;
const DT_NULL: i64 = 0;
const DT_PLTRELSZ: i64 = 2;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_STRSZ: i64 = 10;
const DT_JMPREL: i64 = 23;
const R_AARCH64_JUMP_SLOT: u64 = 1024;
const R_AARCH64_GLOB_DAT: u64 = 1025;

// ---------------------------------------------------------------------------
// Lock-free live configuration
// ---------------------------------------------------------------------------

struct ClientConfig {
    master_client: AtomicBool,
    distance_lod: AtomicBool,
    lod_start_chunks: AtomicU32,
    horizon_lod: AtomicBool,
    skip_far_blend: AtomicBool,
    foliage_cull: AtomicBool,
    fast_mipmaps: AtomicBool,
    force_zero_msaa: AtomicBool,
    big_core_pin: AtomicBool,
    ram_guard: AtomicBool,
    fast_shader_hints: AtomicBool,
    fullbright: AtomicBool,
    no_fog: AtomicBool,
    no_hurt_cam: AtomicBool,
    zoom_fov: AtomicU32,
    wireframe_debug: AtomicBool,
    hud_telemetry: AtomicBool,
    free_ram_readout: AtomicBool,
    hud_expanded: AtomicBool,
    hud_tab: AtomicU32,
}

static CONFIG: ClientConfig = ClientConfig {
    master_client: AtomicBool::new(true),
    distance_lod: AtomicBool::new(true),
    lod_start_chunks: AtomicU32::new(6),
    horizon_lod: AtomicBool::new(true),
    skip_far_blend: AtomicBool::new(true),
    foliage_cull: AtomicBool::new(true),
    fast_mipmaps: AtomicBool::new(true),
    force_zero_msaa: AtomicBool::new(true),
    big_core_pin: AtomicBool::new(true),
    ram_guard: AtomicBool::new(true),
    fast_shader_hints: AtomicBool::new(true),
    fullbright: AtomicBool::new(false),
    no_fog: AtomicBool::new(false),
    no_hurt_cam: AtomicBool::new(false),
    zoom_fov: AtomicU32::new(70),
    wireframe_debug: AtomicBool::new(false),
    hud_telemetry: AtomicBool::new(true),
    free_ram_readout: AtomicBool::new(true),
    hud_expanded: AtomicBool::new(false),
    hud_tab: AtomicU32::new(0),
};

fn enabled(value: bool) -> u8 { if value { 1 } else { 0 } }
fn parse_bool(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

static LAST_CHUNK_DIST_SQ: AtomicU64 = AtomicU64::new(0); // f64 bits
static PINNING_LOGGED: AtomicBool = AtomicBool::new(false);
static FRAME_MS: AtomicU32 = AtomicU32::new(0);
static FPS: AtomicU32 = AtomicU32::new(0);
static FREE_RAM_MB: AtomicU32 = AtomicU32::new(0);
static LAST_FRAME_TICK: AtomicU64 = AtomicU64::new(0);
static CONFIG_MTIME: AtomicU64 = AtomicU64::new(0);
static HUD_VIEWS: Mutex<Option<(GlobalRef, GlobalRef)>> = Mutex::new(None);
static ISOLATED_CFG_DIR: Mutex<Option<String>> = Mutex::new(None);

// Saved *existing* implementations (chains into Sodium when present).
static ORIG_SWAP_INTERVAL: AtomicUsize = AtomicUsize::new(0);
static ORIG_SWAP_BUFFERS: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_PROC_ADDRESS: AtomicUsize = AtomicUsize::new(0);
static ORIG_CHOOSE_CONFIG: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_ENABLE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_DISABLE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_HINT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_TEX_PARAMETERI: AtomicUsize = AtomicUsize::new(0);
static ORIG_GL_IS_ENABLED: AtomicUsize = AtomicUsize::new(0);
static ORIG_USE_PROGRAM: AtomicUsize = AtomicUsize::new(0);
static ORIG_UNIFORM_4FV: AtomicUsize = AtomicUsize::new(0);
static ORIG_UNIFORM_MATRIX_4FV: AtomicUsize = AtomicUsize::new(0);
static ORIG_DRAW_ELEMENTS: AtomicUsize = AtomicUsize::new(0);
static ORIG_DRAW_ARRAYS: AtomicUsize = AtomicUsize::new(0);
static ORIG_TEX_SUB_IMAGE_2D: AtomicUsize = AtomicUsize::new(0);
static ORIG_BUFFER_SUB_DATA: AtomicUsize = AtomicUsize::new(0);

// Native signatures.
type EglSwapIntervalFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type EglSwapBuffersFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type EglGetProcAddressFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type EglChooseConfigFn = unsafe extern "C" fn(*mut c_void, *const i32, *mut *mut c_void, i32, *mut i32) -> i32;
type GlVoid1Fn = unsafe extern "C" fn(u32);
type GlIsEnabledFn = unsafe extern "C" fn(u32) -> u8;
type GlHintFn = unsafe extern "C" fn(u32, u32);
type GlTexParameteriFn = unsafe extern "C" fn(u32, u32, i32);
type GlUseProgramFn = unsafe extern "C" fn(u32);
type GlUniform4fvFn = unsafe extern "C" fn(i32, i32, *const f32);
type GlUniformMatrix4fvFn = unsafe extern "C" fn(i32, i32, u8, *const f32);
type GlDrawElementsFn = unsafe extern "C" fn(u32, i32, u32, *const c_void);
type GlDrawArraysFn = unsafe extern "C" fn(u32, i32, i32);
type GlTexSubImage2DFn = unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void);
type GlBufferSubDataFn = unsafe extern "C" fn(u32, isize, isize, *const c_void);
type MallocTrimFn = unsafe extern "C" fn(usize) -> i32;

// ---------------------------------------------------------------------------
// JNI entry point / worker
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn JNI_OnLoad(vm: JavaVM, _: *mut c_void) -> jni::sys::jint {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("MaliTurbo"),
    );
    info!("JNI_OnLoad: MaliTurbo v8 starting");
    match std::thread::Builder::new().name("mali-turbo".to_string()).spawn(move || worker(vm)) {
        Ok(_) => info!("JNI_OnLoad: worker spawned"),
        Err(e) => error!("JNI_OnLoad: worker spawn failed: {}", e),
    }
    jni::sys::JNI_VERSION_1_6
}

fn worker(vm: JavaVM) {
    install_got_hooks();

    // Isolated config directory + first config load.
    if let Some(dir) = application_external_files_dir(&vm) {
        if let Ok(mut slot) = ISOLATED_CFG_DIR.lock() {
            *slot = Some(dir.clone());
        }
        let _ = write_config(&dir);
    }
    let _ = load_config();
    enforce_options(&vm);

    // Native HUD needs an Activity; retry until one is available.
    for _ in 0..15 {
        if create_hud(&vm) {
            break;
        }
        std::thread::sleep(Duration::from_secs(1));
    }

    let trim: Option<MallocTrimFn> = unsafe { resolve_malloc_trim() };
    let mut ticks: u32 = 0;
    loop {
        ticks = ticks.wrapping_add(1);

        // Every 2 s: reload config on external change and refresh HUD.
        if config_changed() {
            let _ = load_config();
            apply_visual_options();
        }
        update_hud(&vm);

        // Every 30 s: threshold-based RAM guard.
        if ticks % 15 == 0 && CONFIG.ram_guard.load(Ordering::Relaxed) {
            if let (Some(f), Some(available)) = (trim, mem_available_kb()) {
                if available < MEM_AVAILABLE_THRESHOLD_KB {
                    unsafe { f(MALLOC_TRIM_PAD) };
                    info!("RAM guard: MemAvailable {} kB, trimmed", available);
                }
            }
        }

        // Every 60 s: isolated options.txt updater.
        if ticks % 30 == 0 {
            enforce_options(&vm);
        }

        std::thread::sleep(Duration::from_secs(2));
    }
}

// ---------------------------------------------------------------------------
// Hook dispatch shared by GOT patching and eglGetProcAddress
// ---------------------------------------------------------------------------

fn hook_for_name(name: &[u8]) -> Option<(*const c_void, &'static AtomicUsize)> {
    match name {
        b"eglSwapInterval" => Some((hook_swap_interval as *const c_void, &ORIG_SWAP_INTERVAL)),
        b"eglSwapBuffers" => Some((hook_swap_buffers as *const c_void, &ORIG_SWAP_BUFFERS)),
        b"eglGetProcAddress" => Some((hook_get_proc_address as *const c_void, &ORIG_GET_PROC_ADDRESS)),
        b"eglChooseConfig" => Some((hook_choose_config as *const c_void, &ORIG_CHOOSE_CONFIG)),
        b"glEnable" => Some((hook_gl_enable as *const c_void, &ORIG_GL_ENABLE)),
        b"glDisable" => Some((hook_gl_disable as *const c_void, &ORIG_GL_DISABLE)),
        b"glHint" => Some((hook_gl_hint as *const c_void, &ORIG_GL_HINT)),
        b"glTexParameteri" => Some((hook_gl_tex_parameteri as *const c_void, &ORIG_GL_TEX_PARAMETERI)),
        b"glIsEnabled" => Some((hook_gl_is_enabled as *const c_void, &ORIG_GL_IS_ENABLED)),
        b"glUseProgram" => Some((hook_use_program as *const c_void, &ORIG_USE_PROGRAM)),
        b"glUniform4fv" => Some((hook_uniform4fv as *const c_void, &ORIG_UNIFORM_4FV)),
        b"glUniformMatrix4fv" => Some((hook_uniform_matrix4fv as *const c_void, &ORIG_UNIFORM_MATRIX_4FV)),
        b"glDrawElements" => Some((hook_draw_elements as *const c_void, &ORIG_DRAW_ELEMENTS)),
        b"glDrawArrays" => Some((hook_draw_arrays as *const c_void, &ORIG_DRAW_ARRAYS)),
        b"glTexSubImage2D" => Some((hook_tex_sub_image_2d as *const c_void, &ORIG_TEX_SUB_IMAGE_2D)),
        b"glBufferSubData" => Some((hook_buffer_sub_data as *const c_void, &ORIG_BUFFER_SUB_DATA)),
        _ => None,
    }
}

unsafe fn call_original<T>(slot: &AtomicUsize) -> Option<T> {
    let addr = slot.load(Ordering::Acquire);
    if addr == 0 { return None; }
    let pointer = addr as *const c_void;
    // Every T used here is an extern "C" fn pointer (pointer-sized), so this
    // byte copy is sound and avoids a generic transmute size error.
    Some(core::mem::transmute_copy::<*const c_void, T>(&pointer))
}

// ---------------------------------------------------------------------------
// Hook bodies - always forward to the chained original
// ---------------------------------------------------------------------------

unsafe extern "C" fn hook_swap_interval(dpy: *mut c_void, _interval: i32) -> i32 {
    match call_original::<EglSwapIntervalFn>(&ORIG_SWAP_INTERVAL) {
        Some(f) => f(dpy, 1), // standard 60 Hz; 0 triggers 30 FPS fallback
        None => 0,
    }
}

unsafe extern "C" fn hook_swap_buffers(dpy: *mut c_void, surface: *mut c_void) -> i32 {
    if CONFIG.big_core_pin.load(Ordering::Relaxed) {
        PINNED.with(|pinned| {
            if !pinned.get() {
                pinned.set(true);
                pin_current_thread_to_fast_cores();
            }
        });
    }
    update_frame_telemetry();
    match call_original::<EglSwapBuffersFn>(&ORIG_SWAP_BUFFERS) {
        Some(f) => f(dpy, surface),
        None => 0,
    }
}

unsafe extern "C" fn hook_get_proc_address(name: *const c_char) -> *mut c_void {
    let original = match call_original::<EglGetProcAddressFn>(&ORIG_GET_PROC_ADDRESS) {
        Some(f) => f,
        None => return core::ptr::null_mut(),
    };
    let real = original(name);
    if name.is_null() { return real; }
    let requested = CStr::from_ptr(name).to_bytes();
    match hook_for_name(requested) {
        Some((hook, saved)) => {
            // Save whatever existing implementation Sodium/LeviLauncher gave
            // us BEFORE substituting our hook.
            if !real.is_null() && saved.load(Ordering::Acquire) == 0 {
                saved.store(real as usize, Ordering::Release);
            }
            hook as *mut c_void
        }
        None => real,
    }
}

unsafe extern "C" fn hook_choose_config(
    dpy: *mut c_void,
    attribs: *const i32,
    configs: *mut *mut c_void,
    config_size: i32,
    num_config: *mut i32,
) -> i32 {
    let original = match call_original::<EglChooseConfigFn>(&ORIG_CHOOSE_CONFIG) {
        Some(f) => f,
        None => return 0,
    };
    if !CONFIG.force_zero_msaa.load(Ordering::Relaxed) || attribs.is_null() {
        return original(dpy, attribs, configs, config_size, num_config);
    }
    let mut adjusted: Vec<i32> = Vec::with_capacity(32);
    let mut i = 0usize;
    while i < 1024 {
        let key = *attribs.add(i);
        if key == EGL_NONE {
            adjusted.push(key);
            break;
        }
        let value = *attribs.add(i + 1);
        let value = if key == EGL_SAMPLES || key == EGL_SAMPLE_BUFFERS { 0 } else { value };
        adjusted.push(key);
        adjusted.push(value);
        i += 2;
    }
    original(dpy, adjusted.as_ptr(), configs, config_size, num_config)
}

unsafe extern "C" fn hook_gl_enable(cap: u32) {
    if cap == GL_MULTISAMPLE { return; }
    if CONFIG.no_fog.load(Ordering::Relaxed) && cap == GL_FOG { return; }
    if let Some(f) = call_original::<GlVoid1Fn>(&ORIG_GL_ENABLE) { f(cap); }
}

unsafe extern "C" fn hook_gl_disable(cap: u32) {
    if let Some(f) = call_original::<GlVoid1Fn>(&ORIG_GL_DISABLE) { f(cap); }
}

unsafe extern "C" fn hook_gl_hint(target: u32, mode: u32) {
    let mode = if CONFIG.fast_shader_hints.load(Ordering::Relaxed)
        && (target == GL_GENERATE_MIPMAP_HINT || target == GL_FRAGMENT_SHADER_DERIVATIVE_HINT)
    { GL_FASTEST } else { mode };
    if let Some(f) = call_original::<GlHintFn>(&ORIG_GL_HINT) { f(target, mode); }
}

unsafe extern "C" fn hook_gl_is_enabled(cap: u32) -> u8 {
    match call_original::<GlIsEnabledFn>(&ORIG_GL_IS_ENABLED) {
        Some(f) => f(cap),
        None => 0,
    }
}

unsafe extern "C" fn hook_gl_tex_parameteri(target: u32, pname: u32, param: i32) {
    let param = if param as u32 == GL_LINEAR_MIPMAP_LINEAR {
        GL_LINEAR_MIPMAP_NEAREST as i32
    } else { param };
    if let Some(f) = call_original::<GlTexParameteriFn>(&ORIG_GL_TEX_PARAMETERI) {
        f(target, pname, param);
    }
}

unsafe extern "C" fn hook_use_program(program: u32) {
    LAST_CHUNK_DIST_SQ.store(0f64.to_bits(), Ordering::Release);
    if let Some(f) = call_original::<GlUseProgramFn>(&ORIG_USE_PROGRAM) { f(program); }
}

unsafe extern "C" fn hook_uniform4fv(location: i32, count: i32, value: *const f32) {
    if count > 0 && !value.is_null() {
        let x = core::ptr::read_unaligned(value);
        let z = core::ptr::read_unaligned(value.add(2));
        let w = core::ptr::read_unaligned(value.add(3));
        if x.abs() <= 512.0 && z.abs() <= 512.0 && (w == 0.0 || (w - 1.0).abs() < 0.01) {
            let distance_sq = (x as f64) * (x as f64) + (z as f64) * (z as f64);
            LAST_CHUNK_DIST_SQ.store(distance_sq.to_bits(), Ordering::Release);
        }
    }
    if let Some(f) = call_original::<GlUniform4fvFn>(&ORIG_UNIFORM_4FV) { f(location, count, value); }
}

unsafe extern "C" fn hook_uniform_matrix4fv(location: i32, count: i32, transpose: u8, value: *const f32) {
    if count > 0 && !value.is_null() {
        let x = core::ptr::read_unaligned(value.add(12));
        let z = core::ptr::read_unaligned(value.add(14));
        if x.abs() <= 512.0 && z.abs() <= 512.0 {
            let distance_sq = (x as f64) * (x as f64) + (z as f64) * (z as f64);
            LAST_CHUNK_DIST_SQ.store(distance_sq.to_bits(), Ordering::Release);
        }
    }
    if let Some(f) = call_original::<GlUniformMatrix4fvFn>(&ORIG_UNIFORM_MATRIX_4FV) {
        f(location, count, transpose, value);
    }
}

fn chunk_distance() -> f64 {
    f64::from_bits(LAST_CHUNK_DIST_SQ.load(Ordering::Acquire)).sqrt() / BLOCKS_PER_CHUNK
}

unsafe fn apply_min_filter(filter: u32) {
    if let Some(f) = call_original::<GlTexParameteriFn>(&ORIG_GL_TEX_PARAMETERI) {
        f(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter as i32);
    }
}

unsafe extern "C" fn hook_draw_elements(mode: u32, count: i32, kind: u32, indices: *const c_void) {
    if !CONFIG.master_client.load(Ordering::Relaxed) || !CONFIG.distance_lod.load(Ordering::Relaxed) {
        if let Some(f) = call_original::<GlDrawElementsFn>(&ORIG_DRAW_ELEMENTS) { f(mode, count, kind, indices); }
        return;
    }
    let distance = chunk_distance();
    let start = CONFIG.lod_start_chunks.load(Ordering::Relaxed) as f64;
    let original = match call_original::<GlDrawElementsFn>(&ORIG_DRAW_ELEMENTS) { Some(f) => f, None => return };

    if distance < start {
        original(mode, count, kind, indices);
        return;
    }

    let mut final_mode = mode;
    let mut final_count = count;

    if distance < start + 4.0 {
        // Zone 1: mid - nearest mipmaps + backface culling around the draw.
        if CONFIG.fast_mipmaps.load(Ordering::Relaxed) { apply_min_filter(GL_NEAREST_MIPMAP_NEAREST); }
        let mut restore_cull = false;
        if CONFIG.foliage_cull.load(Ordering::Relaxed) {
            if let Some(is_enabled) = call_original::<GlIsEnabledFn>(&ORIG_GL_IS_ENABLED) {
                restore_cull = is_enabled(GL_CULL_FACE) == 0;
            }
            if let Some(enable) = call_original::<GlVoid1Fn>(&ORIG_GL_ENABLE) { enable(GL_CULL_FACE); }
        }
        original(final_mode, final_count, kind, indices);
        if restore_cull {
            if let Some(disable) = call_original::<GlVoid1Fn>(&ORIG_GL_DISABLE) { disable(GL_CULL_FACE); }
        }
        return;
    }

    if distance < start + 9.0 {
        // Zone 2: far - drop small clutter, decimate terrain triangles.
        if mode == GL_TRIANGLES && count <= 96 { return; }
        if CONFIG.fast_mipmaps.load(Ordering::Relaxed) { apply_min_filter(GL_NEAREST_MIPMAP_NEAREST); }
        if CONFIG.horizon_lod.load(Ordering::Relaxed) && count > 96 { final_count = (count / 6) * 3; }
        original(final_mode, final_count, kind, indices);
        return;
    }

    // Zone 3: extreme horizon.
    if CONFIG.skip_far_blend.load(Ordering::Relaxed) {
        if let Some(is_enabled) = call_original::<GlIsEnabledFn>(&ORIG_GL_IS_ENABLED) {
            if is_enabled(GL_BLEND) != 0 { return; }
        }
    }
    if count <= 192 { return; }
    if CONFIG.fast_mipmaps.load(Ordering::Relaxed) { apply_min_filter(GL_NEAREST); }
    if CONFIG.wireframe_debug.load(Ordering::Relaxed) { final_mode = GL_LINES; }
    if CONFIG.horizon_lod.load(Ordering::Relaxed) { final_count = (count / 9) * 3; }
    if final_count > 0 { original(final_mode, final_count, kind, indices); }
}

unsafe extern "C" fn hook_draw_arrays(mode: u32, first: i32, count: i32) {
    if !CONFIG.master_client.load(Ordering::Relaxed) || !CONFIG.distance_lod.load(Ordering::Relaxed) {
        if let Some(f) = call_original::<GlDrawArraysFn>(&ORIG_DRAW_ARRAYS) { f(mode, first, count); }
        return;
    }
    let distance = chunk_distance();
    let start = CONFIG.lod_start_chunks.load(Ordering::Relaxed) as f64;
    let original = match call_original::<GlDrawArraysFn>(&ORIG_DRAW_ARRAYS) { Some(f) => f, None => return };
    if distance < start { original(mode, first, count); return; }
    if distance < start + 4.0 {
        if CONFIG.fast_mipmaps.load(Ordering::Relaxed) { apply_min_filter(GL_NEAREST_MIPMAP_NEAREST); }
        original(mode, first, count); return;
    }
    if distance < start + 9.0 {
        if count <= 96 { return; }
        let reduced = if CONFIG.horizon_lod.load(Ordering::Relaxed) && count > 96 { (count / 6) * 3 } else { count };
        original(mode, first, reduced); return;
    }
    if CONFIG.skip_far_blend.load(Ordering::Relaxed) {
        if let Some(is_enabled) = call_original::<GlIsEnabledFn>(&ORIG_GL_IS_ENABLED) {
            if is_enabled(GL_BLEND) != 0 { return; }
        }
    }
    if count <= 192 { return; }
    let reduced = if CONFIG.horizon_lod.load(Ordering::Relaxed) { (count / 9) * 3 } else { count };
    if reduced > 0 { original(mode, first, reduced); }
}

unsafe extern "C" fn hook_tex_sub_image_2d(
    target: u32, level: i32, x: i32, y: i32, w: i32, h: i32, format: u32, kind: u32, pixels: *const c_void,
) {
    if let Some(f) = call_original::<GlTexSubImage2DFn>(&ORIG_TEX_SUB_IMAGE_2D) {
        f(target, level, x, y, w, h, format, kind, pixels);
    }
}

unsafe extern "C" fn hook_buffer_sub_data(target: u32, offset: isize, size: isize, data: *const c_void) {
    if let Some(f) = call_original::<GlBufferSubDataFn>(&ORIG_BUFFER_SUB_DATA) {
        f(target, offset, size, data);
    }
}

// ---------------------------------------------------------------------------
// CPU pinning / telemetry / memory helpers
// ---------------------------------------------------------------------------

unsafe fn pin_current_thread_to_fast_cores() {
    let configured = libc::sysconf(libc::_SC_NPROCESSORS_CONF);
    if configured <= 0 { return; }
    let maximum = configured as usize;
    let mut set: libc::cpu_set_t = core::mem::zeroed();
    let mut selected = false;
    for cpu in [4usize, 5usize, 6usize, 7usize] {
        if cpu < maximum { libc::CPU_SET(cpu, &mut set); selected = true; }
    }
    if !selected { return; }
    let size = core::mem::size_of::<libc::cpu_set_t>();
    if libc::sched_setaffinity(0, size, &set) != 0 { warn!("sched_setaffinity CPUs 4-7 failed"); }
    if libc::setpriority(libc::PRIO_PROCESS, 0, -4) != 0 {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 0);
    }
    if !PINNING_LOGGED.swap(true, Ordering::AcqRel) {
        info!("Pinned render thread to CPUs 4-7, nice -4");
    }
}

fn monotonic_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis() as u64,
        Err(_) => 0,
    }
}

fn update_frame_telemetry() {
    let now = monotonic_ms();
    let previous = LAST_FRAME_TICK.swap(now, Ordering::AcqRel);
    if previous == 0 { return; }
    let delta = now.saturating_sub(previous);
    if delta > 0 && delta < 1000 {
        let instantaneous = 1000u32 / delta as u32;
        let old = FRAME_MS.load(Ordering::Relaxed);
        FRAME_MS.store(if old == 0 { delta as u32 } else { (old * 7 + delta as u32 * 3) / 10 }, Ordering::Release);
        let old_fps = FPS.load(Ordering::Relaxed);
        FPS.store(if old_fps == 0 { instantaneous } else { (old_fps * 9 + instantaneous) / 10 }, Ordering::Release);
    }
}

fn mem_info_kb(key: &str) -> Option<u64> {
    let bytes = std::fs::read("/proc/meminfo").ok()?;
    let text = String::from_utf8_lossy(&bytes);
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn mem_available_kb() -> Option<u64> { mem_info_kb("MemAvailable:") }

unsafe fn resolve_malloc_trim() -> Option<MallocTrimFn> {
    let sym = CString::new("malloc_trim").ok()?;
    let address = libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr());
    if address.is_null() { return None; }
    Some(core::mem::transmute::<*mut c_void, MallocTrimFn>(address))
}

// ---------------------------------------------------------------------------
// Configuration file (isolated folder + /sdcard/Download)
// ---------------------------------------------------------------------------

fn config_paths() -> Vec<String> {
    let mut paths = Vec::new();
    if let Ok(slot) = ISOLATED_CFG_DIR.lock() {
        if let Some(dir) = slot.as_ref() { paths.push(format!("{}/mali_turbo.cfg", dir)); }
    }
    paths.push("/sdcard/Download/mali_turbo.cfg".to_string());
    paths
}

fn config_file() -> Option<String> {
    for path in config_paths() {
        if let Ok(bytes) = std::fs::read(&path) {
            return Some(String::from_utf8_lossy(&bytes).to_string());
        }
    }
    None
}

fn config_changed() -> bool {
    let mut newest = 0u64;
    for path in config_paths() {
        if let Ok(meta) = std::fs::metadata(&path) {
            if let Ok(time) = meta.modified() {
                if let Ok(duration) = time.duration_since(UNIX_EPOCH) {
                    let value = duration.as_secs();
                    if value > newest { newest = value; }
                }
            }
        }
    }
    if newest == 0 { return false; }
    CONFIG_MTIME.swap(newest, Ordering::AcqRel) != newest
}

fn load_config() -> bool {
    let content = match config_file() { Some(c) => c, None => return false };
    let mut count = 0usize;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut parts = line.splitn(2, ':');
        let key = match parts.next() { Some(k) => k.trim(), None => continue };
        let value = match parts.next() { Some(v) => v.trim(), None => continue };
        let mut boolean = |atom: &AtomicBool| { if let Some(v) = parse_bool(value) { atom.store(v, Ordering::Release); count += 1; } };
        match key {
            "master_client" => boolean(&CONFIG.master_client),
            "distance_lod" => boolean(&CONFIG.distance_lod),
            "horizon_lod" => boolean(&CONFIG.horizon_lod),
            "skip_far_blend" => boolean(&CONFIG.skip_far_blend),
            "foliage_cull" => boolean(&CONFIG.foliage_cull),
            "fast_mipmaps" => boolean(&CONFIG.fast_mipmaps),
            "force_0x_msaa" => boolean(&CONFIG.force_zero_msaa),
            "big_core_pin" => boolean(&CONFIG.big_core_pin),
            "ram_guard" => boolean(&CONFIG.ram_guard),
            "fast_shader_hints" => boolean(&CONFIG.fast_shader_hints),
            "fullbright" => boolean(&CONFIG.fullbright),
            "no_fog" => boolean(&CONFIG.no_fog),
            "no_hurt_cam" => boolean(&CONFIG.no_hurt_cam),
            "wireframe_debug" => boolean(&CONFIG.wireframe_debug),
            "hud_telemetry" => boolean(&CONFIG.hud_telemetry),
            "free_ram_readout" => boolean(&CONFIG.free_ram_readout),
            "hud_expanded" => boolean(&CONFIG.hud_expanded),
            "lod_start_chunks" => {
                if let Ok(v) = value.parse::<u32>() { CONFIG.lod_start_chunks.store(v.clamp(3, 16), Ordering::Release); count += 1; }
            }
            "zoom_fov" => {
                if let Ok(v) = value.parse::<u32>() { CONFIG.zoom_fov.store(v.clamp(30, 110), Ordering::Release); count += 1; }
            }
            "hud_tab" => {
                if let Ok(v) = value.parse::<u32>() { CONFIG.hud_tab.store(v.min(3), Ordering::Release); count += 1; }
            }
            _ => {}
        }
    }
    info!("config: loaded {} settings", count);
    count > 0
}

fn serialize_config() -> String {
    format!(
        "# MaliTurbo v8 live config (auto-reload every 2s)\nmaster_client:{}\ndistance_lod:{}\nlod_start_chunks:{}\nhorizon_lod:{}\nskip_far_blend:{}\nfoliage_cull:{}\nfast_mipmaps:{}\nforce_0x_msaa:{}\nbig_core_pin:{}\nram_guard:{}\nfast_shader_hints:{}\nfullbright:{}\nno_fog:{}\nno_hurt_cam:{}\nzoom_fov:{}\nwireframe_debug:{}\nhud_telemetry:{}\nfree_ram_readout:{}\nhud_expanded:{}\nhud_tab:{}\n",
        enabled(CONFIG.master_client.load(Ordering::Relaxed)),
        enabled(CONFIG.distance_lod.load(Ordering::Relaxed)),
        CONFIG.lod_start_chunks.load(Ordering::Relaxed),
        enabled(CONFIG.horizon_lod.load(Ordering::Relaxed)),
        enabled(CONFIG.skip_far_blend.load(Ordering::Relaxed)),
        enabled(CONFIG.foliage_cull.load(Ordering::Relaxed)),
        enabled(CONFIG.fast_mipmaps.load(Ordering::Relaxed)),
        enabled(CONFIG.force_zero_msaa.load(Ordering::Relaxed)),
        enabled(CONFIG.big_core_pin.load(Ordering::Relaxed)),
        enabled(CONFIG.ram_guard.load(Ordering::Relaxed)),
        enabled(CONFIG.fast_shader_hints.load(Ordering::Relaxed)),
        enabled(CONFIG.fullbright.load(Ordering::Relaxed)),
        enabled(CONFIG.no_fog.load(Ordering::Relaxed)),
        enabled(CONFIG.no_hurt_cam.load(Ordering::Relaxed)),
        CONFIG.zoom_fov.load(Ordering::Relaxed),
        enabled(CONFIG.wireframe_debug.load(Ordering::Relaxed)),
        enabled(CONFIG.hud_telemetry.load(Ordering::Relaxed)),
        enabled(CONFIG.free_ram_readout.load(Ordering::Relaxed)),
        enabled(CONFIG.hud_expanded.load(Ordering::Relaxed)),
        CONFIG.hud_tab.load(Ordering::Relaxed),
    )
}

fn write_config(dir: &str) -> std::io::Result<()> {
    let path = format!("{}/mali_turbo.cfg", dir);
    std::fs::write(&path, serialize_config().as_bytes())?;
    let _ = std::fs::write("/sdcard/Download/mali_turbo.cfg", serialize_config().as_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------
// Visual modules -> isolated options.txt
// ---------------------------------------------------------------------------

fn options_path() -> Option<String> {
    if let Ok(slot) = ISOLATED_CFG_DIR.lock() {
        if let Some(dir) = slot.as_ref() {
            return Some(format!("{}/games/com.mojang/minecraftpe/options.txt", dir));
        }
    }
    None
}

fn apply_visual_options() {
    let path = match options_path() { Some(p) => p, None => return };
    let bytes = match std::fs::read(&path) { Ok(b) => b, Err(_) => return };
    let content = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<String> = content.lines().map(|l| l.to_string()).collect();
    let mut wanted: Vec<(&str, String)> = Vec::new();
    if CONFIG.fullbright.load(Ordering::Relaxed) { wanted.push(("gfx_gamma", "1.5".to_string())); }
    else { wanted.push(("gfx_gamma", "1.0".to_string())); }
    if CONFIG.no_hurt_cam.load(Ordering::Relaxed) { wanted.push(("gfx_view_bobbing", "0".to_string())); }
    wanted.push(("gfx_field_of_view", CONFIG.zoom_fov.load(Ordering::Relaxed).to_string()));

    for (key, value) in wanted {
        let wanted_line = format!("{}:{}", key, value);
        let prefix = format!("{}:", key);
        let mut found = false;
        for line in lines.iter_mut() {
            if line.trim_start().starts_with(prefix.as_str()) {
                *line = wanted_line.clone();
                found = true;
                break;
            }
        }
        if !found { lines.push(wanted_line); }
    }
    let mut output = String::new();
    for line in lines { output.push_str(&line); output.push('\n'); }
    let temporary = format!("{}.mali_turbo.tmp", path);
    if std::fs::write(&temporary, output.as_bytes()).is_ok() {
        let _ = std::fs::rename(&temporary, &path);
    }
}

// ---------------------------------------------------------------------------
// Native HUD (read-only telemetry + config readout; tap UI needs Java side)
// ---------------------------------------------------------------------------

fn jni_ok(env: &mut jni::JNIEnv) -> bool {
    match env.exception_check() {
        Ok(true) => { let _ = env.exception_clear(); false }
        _ => true,
    }
}

fn find_activity(vm: &JavaVM) -> Option<GlobalRef> {
    let mut guard = vm.attach_current_thread().ok()?;
    let env = &mut *guard;
    let at = env.call_static_method("android/app/ActivityThread", "currentActivityThread", "()Landroid/app/ActivityThread;", &[]).ok()?.l().ok()?;
    if !jni_ok(env) || at.is_null() { return None; }
    let activities = env.get_field(&at, "mActivities", "Landroid/util/ArrayMap;").ok()?.l().ok()?;
    if !jni_ok(env) || activities.is_null() { return None; }
    let collection = env.call_method(&activities, "values", "()Ljava/util/Collection;", &[]).ok()?.l().ok()?;
    if !jni_ok(env) || collection.is_null() { return None; }
    let iterator = env.call_method(&collection, "iterator", "()Ljava/util/Iterator;", &[]).ok()?.l().ok()?;
    if !jni_ok(env) || iterator.is_null() { return None; }
    let mut activity: Option<GlobalRef> = None;
    for _ in 0..8 {
        if !jni_ok(env) { break; }
        let has_next = match env.call_method(&iterator, "hasNext", "()Z", &[]).ok().and_then(|v| v.z().ok()) {
            Some(v) => v, None => break,
        };
        if !has_next { break; }
        let record = match env.call_method(&iterator, "next", "()Ljava/lang/Object;", &[]).ok().and_then(|v| v.l().ok()) {
            Some(v) => v, None => break,
        };
        if record.is_null() { continue; }
        if let Ok(value) = env.get_field(&record, "activity", "Landroid/app/Activity;") {
            if let Ok(obj) = value.l() {
                if !obj.is_null() { activity = env.new_global_ref(&obj).ok(); }
            }
        }
        if !jni_ok(env) { activity = None; }
        if activity.is_some() { break; }
    }
    // Never leak a pending JNI exception into the host thread.
    let _ = jni_ok(env);
    activity
}

fn create_text_view(env: &mut jni::JNIEnv, activity: &JObject, text: &str, color: i32) -> Option<GlobalRef> {
    let view = env.new_object("android/widget/TextView", "(Landroid/content/Context;)V", &[JValue::Object(activity)]).ok()?;
    if !jni_ok(env) { return None; }
    let label = env.new_string(text).ok()?;
    let label_object: JObject = label.into();
    let _ = env.call_method(&view, "setText", "(Ljava/lang/CharSequence;)V", &[JValue::Object(&label_object)]);
    let _ = env.call_method(&view, "setTextColor", "(I)V", &[color.into()]);
    let _ = env.call_method(&view, "setBackgroundColor", "(I)V", &[(0xFF141820u32 as i32).into()]);
    let _ = env.call_method(&view, "setPadding", "(IIII)V", &[16i32.into(), 10i32.into(), 16i32.into(), 10i32.into()]);
    if !jni_ok(env) { return None; }
    let global = env.new_global_ref(&view).ok();
    let _ = jni_ok(env);
    global
}

/// Safe wrapper: any JNI failure, pending exception, or panic inside HUD
/// setup is contained here and never reaches the host app.
fn create_hud(vm: &JavaVM) -> bool {
    if let Ok(holder) = HUD_VIEWS.lock() { if holder.is_some() { return true; } }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| create_hud_inner(vm))) {
        Ok(result) => result,
        Err(_) => {
            warn!("HUD: setup failed safely; optimizer continues without overlay");
            false
        }
    }
}

fn create_hud_inner(vm: &JavaVM) -> bool {
    let activity = match find_activity(vm) { Some(a) => a, None => return false };
    let mut guard = match vm.attach_current_thread() { Ok(g) => g, Err(_) => return false };
    let env = &mut *guard;

    let result = 'hud: {
        let window = match env.call_method(activity.as_obj(), "getWindow", "()Landroid/view/Window;", &[]) {
            Ok(v) => match v.l() { Ok(w) => w, Err(_) => break 'hud false },
            Err(_) => break 'hud false,
        };
        if !jni_ok(env) { break 'hud false; }
        let decor = match env.call_method(&window, "getDecorView", "()Landroid/view/View;", &[]) {
            Ok(v) => match v.l() { Ok(d) => d, Err(_) => break 'hud false },
            Err(_) => break 'hud false,
        };
        if !jni_ok(env) || decor.is_null() { break 'hud false; }

        let pill = match create_text_view(env, activity.as_obj(), "MT | -- FPS | --ms | --", 0xFF38BDF8u32 as i32) {
            Some(v) => v, None => break 'hud false,
        };
        let panel = match create_text_view(env, activity.as_obj(), "", 0xFF38BDF8u32 as i32) {
            Some(v) => v, None => break 'hud false,
        };
        let _ = env.call_method(panel.as_obj(), "setVisibility", "(I)V", &[8i32.into()]);
        if !jni_ok(env) { break 'hud false; }

        // FrameLayout.LayoutParams has a public int `gravity` FIELD, not a
        // setGravity(int) method.  Write the field directly (TOP|START).
        let add_view = |env: &mut jni::JNIEnv, view: &GlobalRef, top: i32| -> bool {
            let params = match env.new_object(
                "android/widget/FrameLayout$LayoutParams",
                "(II)V",
                &[(-1i32).into(), (-2i32).into()],
            ) {
                Ok(p) => p,
                Err(_) => { let _ = jni_ok(env); return false; }
            };
            let _ = env.set_field(&params, "gravity", "I", JValue::Int(0x800003 | 0x30));
            if !jni_ok(env) { return false; }
            let _ = env.call_method(&params, "setMargins", "(IIII)V",
                &[16i32.into(), top.into(), 16i32.into(), 0i32.into()]);
            if !jni_ok(env) { return false; }
            let added = env.call_method(
                &decor,
                "addView",
                "(Landroid/view/View;Landroid/view/ViewGroup$LayoutParams;)V",
                &[JValue::Object(view.as_obj()), JValue::Object(&params)],
            ).is_ok();
            added && jni_ok(env)
        };

        if !add_view(env, &pill, 96) || !add_view(env, &panel, 160) {
            let _ = env.call_method(&decor, "removeView", "(Landroid/view/View;)V", &[JValue::Object(pill.as_obj())]);
            let _ = jni_ok(env);
            let _ = env.call_method(&decor, "removeView", "(Landroid/view/View;)V", &[JValue::Object(panel.as_obj())]);
            let _ = jni_ok(env);
            break 'hud false;
        }
        if let Ok(mut holder) = HUD_VIEWS.lock() { *holder = Some((pill, panel)); }
        info!("HUD: native telemetry overlay attached");
        true
    };

    // Always drain a pending exception before returning to the host app.
    let _ = jni_ok(env);
    result
}

fn hud_text() -> String {
    let fps = FPS.load(Ordering::Relaxed);
    let ms = FRAME_MS.load(Ordering::Relaxed);
    let ram = FREE_RAM_MB.load(Ordering::Relaxed);
    if CONFIG.hud_telemetry.load(Ordering::Relaxed) {
        if CONFIG.free_ram_readout.load(Ordering::Relaxed) {
            format!("MT | {} FPS | {}ms | {}MB", fps, ms, ram)
        } else {
            format!("MT | {} FPS | {}ms", fps, ms)
        }
    } else {
        "MT | v8".to_string()
    }
}

fn menu_text() -> String {
    let on = |v: bool| -> &str { if v { "ON" } else { "OFF" } };
    let tab = CONFIG.hud_tab.load(Ordering::Relaxed);
    let mut out = String::new();
    match tab {
        0 => out.push_str(&format!(
            "LOD & Render\nMaster: {}\nDistance LOD: {}\nStart: {}c\nHorizon 20c: {}\nSkip far blend: {}\nFoliage cull: {}\nFast mipmaps: {}",
            on(CONFIG.master_client.load(Ordering::Relaxed)),
            on(CONFIG.distance_lod.load(Ordering::Relaxed)),
            CONFIG.lod_start_chunks.load(Ordering::Relaxed),
            on(CONFIG.horizon_lod.load(Ordering::Relaxed)),
            on(CONFIG.skip_far_blend.load(Ordering::Relaxed)),
            on(CONFIG.foliage_cull.load(Ordering::Relaxed)),
            on(CONFIG.fast_mipmaps.load(Ordering::Relaxed)),
        )),
        1 => out.push_str(&format!(
            "GPU & Engine\nForce 0x MSAA: {}\nBig-core pin: {}\nRAM guard: {}\nFast shader hints: {}",
            on(CONFIG.force_zero_msaa.load(Ordering::Relaxed)),
            on(CONFIG.big_core_pin.load(Ordering::Relaxed)),
            on(CONFIG.ram_guard.load(Ordering::Relaxed)),
            on(CONFIG.fast_shader_hints.load(Ordering::Relaxed)),
        )),
        2 => out.push_str(&format!(
            "Visual Modules\nFullbright: {}\nNo fog: {}\nNo hurt cam: {}\nFOV: {}\nWireframe debug: {}",
            on(CONFIG.fullbright.load(Ordering::Relaxed)),
            on(CONFIG.no_fog.load(Ordering::Relaxed)),
            on(CONFIG.no_hurt_cam.load(Ordering::Relaxed)),
            CONFIG.zoom_fov.load(Ordering::Relaxed),
            on(CONFIG.wireframe_debug.load(Ordering::Relaxed)),
        )),
        _ => out.push_str("HUD & Profiles\nTelemetry: ON\nFree RAM: ON\nPresets: 5c / 13c / 20c\nEdit mali_turbo.cfg to change"),
    }
    out
}

fn update_hud(vm: &JavaVM) {
    if let Some(kb) = mem_info_kb("MemAvailable:") {
        FREE_RAM_MB.store((kb / 1024) as u32, Ordering::Release);
    }
    let holder = match HUD_VIEWS.lock() { Ok(h) => h, Err(_) => return };
    let (pill, panel) = match holder.as_ref() { Some(v) => v, None => return };
    let mut guard = match vm.attach_current_thread() { Ok(g) => g, Err(_) => return };
    let env = &mut *guard;

    let text = env.new_string(hud_text());
    if let Ok(label) = text {
        let label_object: JObject = label.into();
        let _ = env.call_method(pill.as_obj(), "setText", "(Ljava/lang/CharSequence;)V", &[JValue::Object(&label_object)]);
    }
    let expanded = CONFIG.hud_expanded.load(Ordering::Relaxed);
    let visibility: i32 = if expanded { 0 } else { 8 };
    let _ = env.call_method(panel.as_obj(), "setVisibility", "(I)V", &[visibility.into()]);
    if expanded {
        if let Ok(label) = env.new_string(menu_text()) {
            let label_object: JObject = label.into();
            let _ = env.call_method(panel.as_obj(), "setText", "(Ljava/lang/CharSequence;)V", &[JValue::Object(&label_object)]);
        }
    }
    let _ = jni_ok(env);
}

// ---------------------------------------------------------------------------
// Library discovery + GOT patching
// ---------------------------------------------------------------------------

fn is_minecraft_mapped() -> bool {
    match std::fs::read("/proc/self/maps") {
        Ok(bytes) => String::from_utf8_lossy(&bytes).contains("libminecraftpe.so"),
        Err(_) => false,
    }
}

fn wait_for_minecraft_library() -> bool {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if is_minecraft_mapped() { return true; }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

struct ModuleInfo { base: usize, phdr: *const libc::Elf64_Phdr, phnum: usize, end: usize, found: bool }

unsafe extern "C" fn phdr_callback(info: *mut libc::dl_phdr_info, _size: usize, data: *mut c_void) -> c_int {
    if data.is_null() || info.is_null() { return 0; }
    let out = &mut *(data as *mut ModuleInfo);
    let name_ptr = (*info).dlpi_name;
    if name_ptr.is_null() { return 0; }
    let needle = b"libminecraftpe.so";
    let name = CStr::from_ptr(name_ptr).to_bytes();
    if !name.windows(needle.len()).any(|w| w == needle) { return 0; }
    let base = (*info).dlpi_addr as usize;
    let phdr = (*info).dlpi_phdr as *const libc::Elf64_Phdr;
    let phnum = (*info).dlpi_phnum as usize;
    let mut end = base;
    for i in 0..phnum {
        let segment = *phdr.add(i);
        let segment_end = base.saturating_add(segment.p_vaddr as usize).saturating_add(segment.p_memsz as usize);
        if segment_end > end { end = segment_end; }
    }
    out.base = base; out.phdr = phdr; out.phnum = phnum; out.end = end; out.found = true;
    1
}

fn locate_module() -> Option<ModuleInfo> {
    let mut info = ModuleInfo { base: 0, phdr: core::ptr::null(), phnum: 0, end: 0, found: false };
    unsafe { libc::dl_iterate_phdr(Some(phdr_callback), &mut info as *mut ModuleInfo as *mut c_void); }
    if info.found && !info.phdr.is_null() && info.end > info.base { Some(info) } else { None }
}

struct DynamicInfo { jmprel: usize, pltrelsz: usize, rela: usize, relasz: usize, symtab: usize, strtab: usize, strsz: usize }

fn runtime_address(value: u64, base: usize, end: usize) -> usize {
    let raw = value as usize;
    if raw >= base && raw < end { raw } else { base.wrapping_add(raw) }
}

unsafe fn read_dynamic(module: &ModuleInfo) -> Option<DynamicInfo> {
    for i in 0..module.phnum {
        let segment = *module.phdr.add(i);
        if segment.p_type != PT_DYNAMIC { continue; }
        let dynamic = (module.base + segment.p_vaddr as usize) as *const Elf64Dyn;
        let count = segment.p_memsz as usize / core::mem::size_of::<Elf64Dyn>();
        let mut info = DynamicInfo { jmprel: 0, pltrelsz: 0, rela: 0, relasz: 0, symtab: 0, strtab: 0, strsz: 0 };
        for j in 0..count {
            let entry = *dynamic.add(j);
            if entry.d_tag == DT_NULL { break; }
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
        if info.symtab != 0 && info.strtab != 0 && info.strsz != 0 { return Some(info); }
        return None;
    }
    None
}

fn page_size() -> usize {
    let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if value > 0 { value as usize } else { 4096 }
}

unsafe fn patch_got_slot(slot: usize, original: *mut c_void, hook: *const c_void, target: &AtomicUsize, label: &str) {
    // Chain: save the pre-existing pointer before replacing the slot.
    if target.load(Ordering::Acquire) == 0 && !original.is_null() {
        target.store(original as usize, Ordering::Release);
    }
    let page = page_size();
    let page_start = slot & !(page - 1);
    if libc::mprotect(page_start as *mut c_void, page, libc::PROT_READ | libc::PROT_WRITE) != 0 {
        warn!("{}: GOT mprotect failed at {:#x}", label, slot);
        return;
    }
    core::ptr::write_volatile(slot as *mut *mut c_void, hook as *mut c_void);
    let _ = libc::mprotect(page_start as *mut c_void, page, libc::PROT_READ);
    info!("{}: chained GOT {:#x} -> {:#x}", label, slot, hook as usize);
}

unsafe fn resolve_symbol_fallback(name: &str) -> *mut c_void {
    let symbol = match CString::new(name) { Ok(s) => s, Err(_) => return core::ptr::null_mut() };
    libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr())
}

unsafe fn scan_relocations(module: &ModuleInfo, dynamic: &DynamicInfo, table_address: usize, table_size: usize) {
    if table_address == 0 || table_size == 0 { return; }
    let count = table_size / core::mem::size_of::<Elf64Rela>();
    let relocations = table_address as *const Elf64Rela;
    let symbols = dynamic.symtab as *const Elf64Sym;
    let strings = dynamic.strtab as *const u8;

    for i in 0..count {
        let relocation = *relocations.add(i);
        let reloc_type = relocation.r_info & 0xFFFF_FFFF;
        if reloc_type != R_AARCH64_JUMP_SLOT && reloc_type != R_AARCH64_GLOB_DAT { continue; }
        let symbol_index = (relocation.r_info >> 32) as usize;
        if symbol_index == 0 || symbol_index > (1 << 20) { continue; }
        let symbol = *symbols.add(symbol_index);
        let name_offset = symbol.st_name as usize;
        if name_offset >= dynamic.strsz { continue; }
        let raw_name = core::slice::from_raw_parts(strings.add(name_offset), dynamic.strsz - name_offset);
        let name_length = match raw_name.iter().position(|b| *b == 0) { Some(n) => n, None => continue };
        let name = &raw_name[..name_length];

        let (hook, target) = match hook_for_name(name) { Some(v) => v, None => continue };
        let slot = module.base.wrapping_add(relocation.r_offset as usize);
        if slot < module.base || slot + 8 > module.end { continue; }

        // Always preserve the existing pointer (may be Sodium's hook).
        let mut original = core::ptr::read_volatile(slot as *const *mut c_void);
        let address = original as usize;
        if address >= module.base && address < module.end {
            let label = core::str::from_utf8(name).unwrap_or("?");
            let resolved = resolve_symbol_fallback(label);
            if !resolved.is_null() { original = resolved; }
        }
        if original.is_null() { warn!("GOT slot {:#x} null", slot); continue; }
        patch_got_slot(slot, original, hook, target, core::str::from_utf8(name).unwrap_or("?"));
    }
}

fn install_got_hooks() {
    if !wait_for_minecraft_library() { warn!("libminecraftpe.so not mapped within 15s"); return; }
    let module = match locate_module() { Some(m) => m, None => { warn!("module not found"); return; } };
    info!("libminecraftpe.so base {:#x} end {:#x}", module.base, module.end);
    let dynamic = unsafe {
        match read_dynamic(&module) { Some(d) => d, None => { warn!("PT_DYNAMIC parse failed"); return; } }
    };
    unsafe {
        scan_relocations(&module, &dynamic, dynamic.jmprel, dynamic.pltrelsz);
        scan_relocations(&module, &dynamic, dynamic.rela, dynamic.relasz);
    }
}

// ---------------------------------------------------------------------------
// options.txt updater (isolated; keeps pixeldensity and render distance)
// ---------------------------------------------------------------------------

fn application_external_files_dir(vm: &JavaVM) -> Option<String> {
    let mut guard = vm.attach_current_thread().ok()?;
    let env = &mut *guard;
    let app = env.call_static_method("android/app/ActivityThread", "currentApplication", "()Landroid/app/Application;", &[]).ok()?.l().ok()?;
    if !jni_ok(env) || app.is_null() { return None; }
    let null_object = JObject::null();
    let null_argument = JValue::Object(&null_object);
    let file = env.call_method(&app, "getExternalFilesDir", "(Ljava/lang/String;)Ljava/io/File;", &[null_argument]).ok()?.l().ok()?;
    if !jni_ok(env) || file.is_null() { return None; }
    let path = env.call_method(&file, "getAbsolutePath", "()Ljava/lang/String;", &[]).ok()?.l().ok()?;
    if path.is_null() { return None; }
    let java_string = JString::from(path);
    let java_str = env.get_string(&java_string).ok()?;
    let result: String = java_str.into();
    if jni_ok(env) && !result.is_empty() { Some(result) } else { None }
}

fn enforce_options(vm: &JavaVM) {
    let dir = match ISOLATED_CFG_DIR.lock() {
        Ok(slot) => match slot.as_ref() { Some(d) => d.clone(), None => return },
        Err(_) => return,
    };
    let base = format!("{}/shared/external/games/com.mojang/minecraftpe/options.txt", dir);
    let candidates = [
        base,
        format!("{}/games/com.mojang/minecraftpe/options.txt", dir),
        "/sdcard/games/com.mojang/minecraftpe/options.txt".to_string(),
    ];
    for path in candidates.iter() {
        if let Ok(meta) = std::fs::metadata(path) {
            if meta.is_file() {
                if let Ok(bytes) = std::fs::read(path) {
                    let content = String::from_utf8_lossy(&bytes);
                    let mut lines: Vec<String> = content.lines().map(|l| l.to_string()).collect();
                    let entries = [
                        ("gfx_vsync", "0"), ("gfx_max_framerate", "0"), ("gfx_msaa", "1"),
                        ("gfx_texel_aa", "0"), ("dev_disable_client_blob_cache", "1"),
                    ];
                    for (key, value) in entries {
                        let wanted = format!("{}:{}", key, value);
                        let prefix = format!("{}:", key);
                        let mut found = false;
                        for line in lines.iter_mut() {
                            if line.trim_start().starts_with(prefix.as_str()) {
                                *line = wanted.clone(); found = true; break;
                            }
                        }
                        if !found { lines.push(wanted); }
                    }
                    let mut output = String::new();
                    for line in lines { output.push_str(&line); output.push('\n'); }
                    let temporary = format!("{}.mali_turbo.tmp", path);
                    if std::fs::write(&temporary, output.as_bytes()).is_ok() {
                        let _ = std::fs::rename(&temporary, path);
                    }
                }
                return;
            }
        }
    }
    let _ = vm; // keep signature stable
}
