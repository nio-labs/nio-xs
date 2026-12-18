//! # `nioxs-ffi` — Thin C-ABI Wrapper Around `nioxs-sdk`
//!
//! Designed for `dart:ffi` (Flutter iOS/Android/Desktop), Swift/Kotlin, and C/C++ consumers.
//! See `include/nio.h` for the generated C header.

use nioxs_sdk::{DevicePref, GenerateOpts, NioSdk};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Mutex;
use tokio::runtime::Runtime;

/// Opaque handle owning a `NioSdk` instance and Tokio runtime.
pub struct NioSdkHandle {
    sdk: Mutex<NioSdk>,
    rt: Runtime,
}

/// Progress callback invoked during `nio_sdk_pull`.
pub type NioProgressCallback = Option<
    extern "C" fn(
        artifact_id: *const c_char,
        downloaded_bytes: u64,
        total_bytes: u64,
        user_data: *mut c_void,
    ),
>;

/// Token streaming callback invoked during `nio_sdk_generate_stream`.
pub type NioTokenCallback =
    Option<extern "C" fn(token_utf8: *const c_char, user_data: *mut c_void)>;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(s).ok();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char, field: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("Null pointer passed for '{field}'"));
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in '{field}': {e}"))
}

fn device_pref_from_i32(v: c_int) -> DevicePref {
    match v {
        1 => DevicePref::Gpu,
        2 => DevicePref::Cpu,
        _ => DevicePref::Auto,
    }
}

/// Returns the last thread-local error message (borrowed; do NOT free), or NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn nio_sdk_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|c| c.as_ptr())
            .unwrap_or(std::ptr::null())
    })
}

/// Frees a heap-allocated C string returned by `nioxs-ffi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            let _ = CString::from_raw(s);
        }
    }
}

/// Initializes the SDK handle.
/// `device_pref`: 0 = Auto, 1 = Gpu, 2 = Cpu.
/// Returns NULL on failure (inspect `nio_sdk_last_error()`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_init(
    models_dir: *const c_char,
    device_pref: c_int,
) -> *mut NioSdkHandle {
    clear_last_error();
    let res = std::panic::catch_unwind(|| {
        let dir_str = unsafe { cstr_to_str(models_dir, "models_dir") }?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("Failed to create Tokio runtime: {e}"))?;
        let sdk = NioSdk::init(PathBuf::from(dir_str), device_pref_from_i32(device_pref))
            .map_err(|e| format!("{e:#}"))?;
        Ok::<NioSdkHandle, String>(NioSdkHandle {
            sdk: Mutex::new(sdk),
            rt,
        })
    });
    match res {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)),
        Ok(Err(e)) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("Panic in nio_sdk_init");
            std::ptr::null_mut()
        }
    }
}

/// Frees a `NioSdkHandle` created by `nio_sdk_init`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_free(handle: *mut NioSdkHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

/// Returns a JSON array string of `CatalogEntry` items. Caller must free via `nio_sdk_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_catalog_json(handle: *mut NioSdkHandle) -> *mut c_char {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return std::ptr::null_mut();
    }
    let h = unsafe { &*handle };
    let Ok(sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return std::ptr::null_mut();
    };
    let catalog = sdk.catalog();
    match serde_json::to_string(&catalog)
        .map_err(|e| e.to_string())
        .and_then(|s| CString::new(s).map_err(|e| e.to_string()))
    {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Downloads model/LoRA artifacts for `id` with SHA-256 verification.
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_pull(
    handle: *mut NioSdkHandle,
    id: *const c_char,
    on_progress: NioProgressCallback,
    user_data: *mut c_void,
) -> c_int {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return -1;
    }
    let id_str = match unsafe { cstr_to_str(id, "id") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let h = unsafe { &*handle };
    let Ok(sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return -1;
    };
    let ud = user_data as usize;
    let res = h.rt.block_on(sdk.pull(id_str, move |prog| {
        if let Some(cb) = on_progress {
            if let Ok(c_id) = CString::new(prog.artifact_id) {
                cb(
                    c_id.as_ptr(),
                    prog.downloaded_bytes,
                    prog.total_bytes,
                    ud as *mut c_void,
                );
            }
        }
    }));
    match res {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(format!("{e:#}"));
            -1
        }
    }
}

/// Loads `tier` and optional `lora` (pass NULL for base model).
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_load(
    handle: *mut NioSdkHandle,
    tier: *const c_char,
    lora: *const c_char,
) -> c_int {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return -1;
    }
    let tier_str = match unsafe { cstr_to_str(tier, "tier") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let lora_opt = if lora.is_null() {
        None
    } else {
        match unsafe { cstr_to_str(lora, "lora") } {
            Ok(s) => Some(s),
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        }
    };
    let h = unsafe { &*handle };
    let Ok(mut sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return -1;
    };
    match sdk.load(tier_str, lora_opt) {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(format!("{e:#}"));
            -1
        }
    }
}

/// Unloads the currently active model/tier.
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_unload(handle: *mut NioSdkHandle) -> c_int {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return -1;
    }
    let h = unsafe { &*handle };
    let Ok(mut sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return -1;
    };
    sdk.unload();
    0
}

/// Streams generated tokens via `on_token` and returns 0 on success, non-zero on error.
/// `opts_json` may be NULL for defaults.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_generate_stream(
    handle: *mut NioSdkHandle,
    prompt: *const c_char,
    opts_json: *const c_char,
    on_token: NioTokenCallback,
    user_data: *mut c_void,
) -> c_int {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return -1;
    }
    let prompt_str = match unsafe { cstr_to_str(prompt, "prompt") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let opts: GenerateOpts = if opts_json.is_null() {
        GenerateOpts::default()
    } else {
        match unsafe { cstr_to_str(opts_json, "opts_json") }
            .and_then(|s| serde_json::from_str(s).map_err(|e| format!("Invalid opts_json: {e}")))
        {
            Ok(o) => o,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        }
    };
    let h = unsafe { &*handle };
    let Ok(sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return -1;
    };
    let ud = user_data as usize;
    let res = h.rt.block_on(sdk.generate_stream(prompt_str, opts, |tok| {
        if let Some(cb) = on_token {
            if let Ok(c_tok) = CString::new(tok) {
                cb(c_tok.as_ptr(), ud as *mut c_void);
            }
        }
    }));
    match res {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(format!("{e:#}"));
            -1
        }
    }
}

/// Appends a taught fact to `mink_memory.jsonl`. Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_teach(
    handle: *mut NioSdkHandle,
    trigger: *const c_char,
    fact: *const c_char,
) -> c_int {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return -1;
    }
    let trig = match unsafe { cstr_to_str(trigger, "trigger") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let content = match unsafe { cstr_to_str(fact, "fact") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let h = unsafe { &*handle };
    let Ok(sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return -1;
    };
    match sdk.teach(trig, content) {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(format!("{e:#}"));
            -1
        }
    }
}

/// Returns a JSON array string of `MinkMemory` items. Caller must free via `nio_sdk_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nio_sdk_memories_json(handle: *mut NioSdkHandle) -> *mut c_char {
    clear_last_error();
    if handle.is_null() {
        set_last_error("Null NioSdkHandle");
        return std::ptr::null_mut();
    }
    let h = unsafe { &*handle };
    let Ok(sdk) = h.sdk.lock() else {
        set_last_error("SDK mutex poisoned");
        return std::ptr::null_mut();
    };
    let memories = sdk.memories();
    match serde_json::to_string(&memories)
        .map_err(|e| e.to_string())
        .and_then(|s| CString::new(s).map_err(|e| e.to_string()))
    {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_init_catalog_teach_memories_unload_free() {
        let dir = std::env::temp_dir().join(format!("nioxs_ffi_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c_dir = CString::new(dir.to_string_lossy().as_ref()).expect("cstr dir");

        unsafe {
            let handle = nio_sdk_init(c_dir.as_ptr(), 0);
            assert!(!handle.is_null(), "nio_sdk_init failed");

            let cat_ptr = nio_sdk_catalog_json(handle);
            assert!(!cat_ptr.is_null());
            let cat_str = CStr::from_ptr(cat_ptr).to_str().expect("utf8");
            assert!(cat_str.contains("orca-xs"));
            assert!(cat_str.contains("mink-1.5b"));
            nio_sdk_string_free(cat_ptr);

            let trig = CString::new("os").expect("trig");
            let fact = CString::new("Linux").expect("fact");
            assert_eq!(nio_sdk_teach(handle, trig.as_ptr(), fact.as_ptr()), 0);

            let mem_ptr = nio_sdk_memories_json(handle);
            assert!(!mem_ptr.is_null());
            let mem_str = CStr::from_ptr(mem_ptr).to_str().expect("utf8");
            assert!(mem_str.contains("Linux"));
            nio_sdk_string_free(mem_ptr);

            assert_eq!(nio_sdk_unload(handle), 0);
            nio_sdk_free(handle);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
