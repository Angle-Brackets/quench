use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DYNARMIC_REPO: &str = "https://github.com/azahar-emu/dynarmic.git";
const DYNARMIC_REV: &str = "a46601580d5512d324104f985b5f0209dc980ddc";
const REQUIRED_SUBMODULES_COMMON: &[&str] = &[
    "externals/fmt",
    "externals/mcl",
    "externals/robin-map",
    "externals/oaknut",
];
const REQUIRED_SUBMODULES_X64: &[&str] = &[
    "externals/xbyak",
    "externals/zycore",
    "externals/zydis",
];

fn run(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {label} ({cmd:?}): {e}"));
    if !status.success() {
        panic!("{label} failed with status {status} ({cmd:?})");
    }
}

fn command_exists(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn current_git_head(dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["-C"])
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn ensure_dynarmic_checkout(src_dir: &Path, target_arch: &str) {
    let has_cmake = src_dir.join("CMakeLists.txt").is_file();
    let head_ok = has_cmake && current_git_head(src_dir).as_deref() == Some(DYNARMIC_REV);

    if !head_ok {
        if let Some(parent) = src_dir.parent() {
            fs::create_dir_all(parent).expect("create dynarmic parent dir");
        }
        if !src_dir.join(".git").exists() {
            fs::create_dir_all(src_dir).expect("create dynarmic src dir");
            run(
                Command::new("git").arg("init").arg(src_dir),
                "git init dynarmic",
            );
            run(
                Command::new("git")
                    .args(["-C"])
                    .arg(src_dir)
                    .args(["remote", "add", "origin", DYNARMIC_REPO]),
                "git remote add origin",
            );
        }
        run(
            Command::new("git")
                .args(["-C"])
                .arg(src_dir)
                .args(["fetch", "--depth", "1", "origin", DYNARMIC_REV]),
            "git fetch pinned dynarmic",
        );
        run(
            Command::new("git")
                .args(["-C"])
                .arg(src_dir)
                .args(["checkout", "--detach", "FETCH_HEAD"]),
            "git checkout pinned dynarmic",
        );
    }

    let mut subs: Vec<&str> = REQUIRED_SUBMODULES_COMMON.to_vec();
    if target_arch == "x86_64" {
        subs.extend_from_slice(REQUIRED_SUBMODULES_X64);
    }
    let missing_sub = subs.iter().any(|sub| {
        !src_dir.join(sub).join("CMakeLists.txt").is_file()
            && !src_dir.join(sub).join("include").is_dir()
            && !src_dir.join(sub).join("xbyak").is_dir()
    });
    if !head_ok || missing_sub {
        let mut cmd = Command::new("git");
        cmd.args(["-C"])
            .arg(src_dir)
            .args(["submodule", "update", "--init", "--depth", "1", "--"]);
        cmd.args(&subs);
        run(&mut cmd, "git submodule update required externals");
    }
}

fn find_boost_include_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(inc) = env::var("BOOST_INCLUDE_DIR") {
        candidates.push(PathBuf::from(inc));
    }
    if let Ok(root) = env::var("BOOST_ROOT") {
        let p = PathBuf::from(root);
        candidates.push(p.join("include"));
        candidates.push(p);
    }
    candidates.push(PathBuf::from("/usr/include"));
    candidates.push(PathBuf::from("/opt/homebrew/include"));
    candidates.push(PathBuf::from("/opt/homebrew/opt/boost/include"));
    candidates.push(PathBuf::from("/usr/local/include"));
    if let Ok(home) = env::var("HOME") {
        candidates.push(PathBuf::from(home).join(".local/astron-deps/include"));
    }

    candidates
        .into_iter()
        .find(|p| p.join("boost/version.hpp").is_file())
}

fn collect_static_libs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_static_libs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("a") {
            out.push(path);
        }
    }
}

fn find_and_link_lib(libs: &[PathBuf], expected_stem_lower: &str, required: bool) -> bool {
    let target = format!("lib{expected_stem_lower}.a");
    if let Some(found) = libs.iter().find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase() == target)
    }) {
        let dir = found.parent().expect("archive parent");
        let file = found.file_name().unwrap().to_str().unwrap();
        let stem = &file[3..file.len() - 2];
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={stem}");
        true
    } else if required {
        panic!(
            "missing required static archive matching {target}; found: {:?}",
            libs.iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                .collect::<Vec<_>>()
        );
    } else {
        false
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cpp/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cpp/dynarmic_shim.h");
    println!("cargo:rerun-if-changed=cpp/dynarmic_shim.cpp");
    println!("cargo:rerun-if-env-changed=DYNARMIC_DIR");
    println!("cargo:rerun-if-env-changed=DYNARMIC_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=BOOST_ROOT");
    println!("cargo:rerun-if-env-changed=BOOST_INCLUDE_DIR");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_arch != "x86_64" && target_arch != "aarch64" {
        panic!("quench-dynarmic-fuzz only supports x86_64 and aarch64 hosts (got {target_arch})");
    }
    if target_os != "linux" && target_os != "macos" {
        panic!("quench-dynarmic-fuzz currently supports linux and macos hosts (got {target_os})");
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");

    let src_dir = env::var_os("DYNARMIC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root.join("target/dynarmic-src"));
    let target = env::var("TARGET").unwrap_or_else(|_| format!("{target_arch}-{target_os}"));
    let build_dir = env::var_os("DYNARMIC_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root.join("target/dynarmic-build").join(&target));

    ensure_dynarmic_checkout(&src_dir, &target_arch);

    let boost_inc = find_boost_include_dir().unwrap_or_else(|| {
        panic!(
            "Boost headers (boost/version.hpp) not found. \
             Install libboost-dev (Linux) / boost (macOS) or set BOOST_INCLUDE_DIR / BOOST_ROOT."
        )
    });

    fs::create_dir_all(&build_dir).expect("create dynarmic build dir");

    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg(manifest_dir.join("cpp"))
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!("-DDYNARMIC_SOURCE_DIR={}", src_dir.display()))
        .arg(format!("-DBoost_INCLUDE_DIR={}", boost_inc.display()))
        .arg("-DDYNARMIC_FRONTENDS=A32")
        .arg("-DDYNARMIC_USE_BUNDLED_EXTERNALS=ON")
        .arg("-DDYNARMIC_TESTS=OFF")
        .arg("-DDYNARMIC_USE_LLVM=OFF")
        .arg("-DDYNARMIC_WARNINGS_AS_ERRORS=OFF");
    if let Some(boost_prefix) = boost_inc.parent() {
        cfg.arg(format!("-DBoost_ROOT={}", boost_prefix.display()));
        cfg.arg(format!("-DCMAKE_PREFIX_PATH={}", boost_prefix.display()));
    }
    if command_exists("ninja") {
        cfg.args(["-G", "Ninja"]);
    }
    run(&mut cfg, "cmake configure dynarmic shim");

    let mut bld = Command::new("cmake");
    bld.args(["--build"])
        .arg(&build_dir)
        .args(["--config", "Release", "--parallel"]);
    run(&mut bld, "cmake build dynarmic shim");

    let mut libs = Vec::new();
    collect_static_libs(&build_dir, &mut libs);
    libs.sort();

    // Link order matters for GNU ld static archives (caller before callee).
    find_and_link_lib(&libs, "quench_dynarmic_shim", true);
    find_and_link_lib(&libs, "dynarmic", true);
    find_and_link_lib(&libs, "mcl", true);
    find_and_link_lib(&libs, "fmt", true);
    if target_arch == "x86_64" {
        find_and_link_lib(&libs, "zydis", true);
        find_and_link_lib(&libs, "zycore", true);
    } else {
        let _ = find_and_link_lib(&libs, "zydis", false);
        let _ = find_and_link_lib(&libs, "zycore", false);
    }

    match target_os.as_str() {
        "linux" => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=rt");
        }
        "macos" => {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        _ => {}
    }
}
