# SPDX-License-Identifier: GPL-3.0-or-later
# The release split: xc2_rt.dll holds the runtime and the boot code, and the player's exe is only a stub linked
# against the libraries lifted from their own dump. Upstream builds it the same way (game-build/fefw/CMakeLists.txt
# with FEFW_RT_DLL=ON); the point is that the exe can then be built by Zig with no MSVC and no Windows SDK.
#
#   pwsh tools\build\build-release.ps1          # configure + build the DLL, compile the lift, link the exe
#
# Nothing here is derived from the game: the DLL is our own code plus the runtime, and the lifted libraries are
# imported from the work folder by the build script, never by this project.
cmake_minimum_required(VERSION 3.25)
project(xc2_rt CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static MSVC runtime (/MT), as build-boot.ps1 uses for the exe.
if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

get_filename_component(XC2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
# The build stamp the runtime logs (xc2/src/xc2_boot.cpp): the nearest tag plus the commit, so a player's log says
# which build ran. Outside a git checkout (a source tarball) it says "unknown" rather than a stale literal.
if(NOT DEFINED XC2_BUILD_STAMP)
    execute_process(COMMAND git -C "${XC2_ROOT}" describe --tags --always --dirty
                    OUTPUT_VARIABLE XC2_BUILD_STAMP OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _stamp_rc)
    if(_stamp_rc OR NOT XC2_BUILD_STAMP)
        set(XC2_BUILD_STAMP "unknown")
    endif()
endif()
message(STATUS "xc2 build stamp: ${XC2_BUILD_STAMP}")
set(FEFW "${XC2_ROOT}/third_party/fefw-recomp")
# The headers of the pinned third-party libraries live in the runtime's own build tree (FetchContent).
set(GFX "${FEFW}/build/runtime-gfx")

set(NXRT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NXRT_BUILD_GFX ON CACHE BOOL "" FORCE)
set(NXRT_BUILD_GAMES ON CACHE BOOL "" FORCE)
set(NXRT_GAMES "xc2ns2" CACHE STRING "" FORCE)
set(NXRT_TEST_GAME "xc2ns2" CACHE STRING "" FORCE)
set(NXRT_RECOMP_INCLUDE "${FEFW}/recomp/include" CACHE PATH "")

# BLD-01: enable CMPXCHG16B (-mcx16) and the compat baseline (-msse4.2 -mpopcnt) across nxrt, nxrt_gfx,
# nxrt_game_xc2ns2_core, and xc2_rt. Lifted code already requires +cx16+sse4_2+popcnt (build-release.ps1),
# so this adds no CPU requirement and enables native 16-byte lock-free atomics, SSE4.2, and hardware POPCNT.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C,CXX>:-mcx16>
        $<$<COMPILE_LANGUAGE:C,CXX>:-msse4.2>
        $<$<COMPILE_LANGUAGE:C,CXX>:-mpopcnt>)
endif()

# libvorbis (BSD-3): the movie player's sound (movie::AudioDecoder). The detection lives in the runtime's own
# runtime/cmake/media_deps.cmake and nowhere else, so every tree that builds the runtime - this release project and the
# bare development tree the tests use - gets the same answer from the same code. Set VCPKG_ROOT, or pass
# -DNXRT_VORBIS_ROOT=<vcpkg>/installed/x64-windows-static. Do not add a literal install path here: a hardcoded one used
# to live in this file and was the only reason the release DLL had libvorbis while the development tree did not.
add_subdirectory("${FEFW}/runtime" runtime)

# A release runtime without libvorbis is not a silent-sound problem: the film's audio track never advances, never
# reports end of stream, and the player's AllTracksEndOfStream therefore never completes - the scene forces its
# hand-back 35 s later and the second cutscene of a pair looks frozen. Refuse to build one by accident; the CI's
# no-vorbis variant asks for it explicitly.
if(NOT NXRT_VORBIS_LIB AND NOT NXRT_ALLOW_NO_VORBIS)
    message(FATAL_ERROR
        "libvorbis was not found, so a film's audio track would never report end of stream.\n"
        "  Set VCPKG_ROOT, or pass -DNXRT_VORBIS_ROOT=<vcpkg>/installed/x64-windows-static.\n"
        "  A runtime built without it still draws the picture, but the second cutscene of a pair freezes for 35 s.\n"
        "  Pass -DNXRT_ALLOW_NO_VORBIS=ON only for a deliberately silent build (tests).")
endif()
message(STATUS "nxrt: libvorbis ${NXRT_VORBIS_LIB} (movie audio)")

add_library(xc2_rt SHARED
    "${XC2_ROOT}/xc2/src/xc2_boot.cpp"
    "${XC2_ROOT}/xc2/src/aegis/xc2_dual_aegis.cpp"
    "${XC2_ROOT}/xc2/src/boot/xc2_shader_prepare.cpp"
    "${XC2_ROOT}/xc2/src/camera/xc2_freecam.cpp"
    "${XC2_ROOT}/xc2/src/diag/xc2_probes.cpp"
    "${XC2_ROOT}/xc2/src/display/xc2_native_res.cpp"
    "${XC2_ROOT}/xc2/src/env/xc2_world_env_debug.cpp"
    "${XC2_ROOT}/xc2/src/fps/xc2_frame_rate.cpp"
    "${XC2_ROOT}/xc2/src/gfx/xc2_manual_exposure.cpp"
    "${XC2_ROOT}/xc2/src/gfx/xc2_qte_ring.cpp"
    "${XC2_ROOT}/xc2/src/grass/xc2_seam_grass.cpp"
    "${XC2_ROOT}/xc2/src/input/xc2_live_input.cpp"
    "${XC2_ROOT}/xc2/src/pbr/xc2_pbr_lighting.cpp"
    "${XC2_ROOT}/xc2/src/physics/xc2_bone_probe.cpp"
    "${XC2_ROOT}/xc2/src/play/xc2_play_defaults.cpp"
    "${XC2_ROOT}/xc2/src/x2_opus301.cpp"
    "${XC2_ROOT}/xc2/src/x2_audio301.cpp"
    "${XC2_ROOT}/xc2/src/xc2_nav_overlay.cpp"
    "${XC2_ROOT}/xc2/src/xc2_nav_mesh.cpp"
    "${XC2_ROOT}/xc2/src/xc2_party_overlay.cpp"
    "${XC2_ROOT}/xc2/src/xc2_game_state.cpp"
    "${XC2_ROOT}/xc2/src/xc2_party_switch.cpp"
    "${XC2_ROOT}/xc2/src/xc2_wardrobe.cpp"
    "${XC2_ROOT}/xc2/src/xc2_weapon_transmog.cpp"
    "${XC2_ROOT}/xc2/src/xc2_gfx_enhance.cpp"
    "${XC2_ROOT}/xc2/src/xc2_prompts.cpp"
    "${XC2_ROOT}/xc2/src/xc2_toon_grad.cpp"
    "${XC2_ROOT}/xc2/src/voice/xc2_voice_db.cpp"
    "${XC2_ROOT}/xc2/src/voice/xc2_voice_director.cpp"
    "${XC2_ROOT}/xc2/src/voice/xc2_voice_renderer.cpp"
    "${XC2_ROOT}/xc2/src/voice/xc2_voice_hooks.cpp"
    "${XC2_ROOT}/xc2/src/voice/xc2_voice_overlay.cpp"
    src/xc2_rt.def)
target_include_directories(xc2_rt PRIVATE
    "${XC2_ROOT}/xc2/src"
    "${NXRT_RECOMP_INCLUDE}"
    "${FEFW}/runtime/include"
    "${FEFW}/runtime/games"
    # play_types.h (the binding engine's vocabulary) lives beside the play sources, not in include/:
    # play/xc2_play_defaults.cpp and input/xc2_live_input.cpp need it for factory bindings and Act slots.
    "${FEFW}/runtime/src/gfx/play"
    "${GFX}/_deps/volk-src"
    "${GFX}/_deps/vulkan_headers-src/include"
    "${GFX}/_deps/vma-src/include"
    "${GFX}/_deps/sdl3-src/include")
target_compile_definitions(xc2_rt PRIVATE XC2_RT_DLL=1 XC2_MODULES_7=1 XC2_BUILD_STAMP="${XC2_BUILD_STAMP}")
# libvorbis reaches the DLL through nxrt: runtime/cmake/media_deps.cmake links it PUBLIC, and nxrt is linked below.

target_link_libraries(xc2_rt PRIVATE
    nxrt_game_xc2ns2_core nxrt_gfx nxrt
    kernel32 user32 gdi32 winmm imm32 ole32 oleaut32 version uuid advapi32 setupapi shell32 dinput8 psapi)
# /HIGHENTROPYVA:NO keeps the guest ranges at 0x71_0000_0000 free, which is what the runtime needs to map the
# game's address space. /OPT:REF /OPT:ICF must be explicit because /DEBUG disables them by default on lld-link.
target_link_options(xc2_rt PRIVATE /HIGHENTROPYVA:NO /DEBUG /OPT:REF /OPT:ICF "/PDB:${CMAKE_CURRENT_BINARY_DIR}/xc2_rt.pdb" "/MAP:${CMAKE_CURRENT_BINARY_DIR}/xc2_rt.map")
# A local diagnostic build (not shipped): keep a PDB so a freeze dump's xc2_rt.dll+0x... frames can be named with llvm-pdbutil.
# A freeze report alone says which host function a stuck thread is in, which is otherwise guesswork.
option(NXRT_DLL_SYMBOLS "Link xc2_rt.dll with a PDB for the crash dump's offsets" OFF)
if(NXRT_DLL_SYMBOLS)
    target_link_options(xc2_rt PRIVATE /DEBUG "/PDB:${CMAKE_CURRENT_BINARY_DIR}/xc2_rt.pdb")
endif()

# BLD-02: opt-in Clang ThinLTO across the 4 core runtime targets (default OFF for fast dev incremental links;
# pass -DXC2_RUNTIME_THINLTO=ON or build-release.ps1 -ThinLto for A/B and release builds).
# Reference (earliest visible): metrist38/fefw-recomp@fba540b (2026-11-27); XC1DE cdc69de / Aionios 45e3d26.
option(XC2_RUNTIME_THINLTO "Build nxrt, nxrt_gfx, nxrt_game_xc2ns2_core and xc2_rt with Clang ThinLTO (-flto=thin)" OFF)
if(XC2_RUNTIME_THINLTO)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "XC2_RUNTIME_THINLTO=ON requires Clang (clang-cl + lld-link)")
    endif()
    foreach(_lto_tgt IN ITEMS nxrt nxrt_gfx nxrt_game_xc2ns2_core xc2_rt)
        if(TARGET ${_lto_tgt})
            target_compile_options(${_lto_tgt} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-flto=thin>)
        endif()
    endforeach()
    target_link_options(xc2_rt PRIVATE /OPT:REF /OPT:ICF "/lldltocache:${CMAKE_CURRENT_BINARY_DIR}/thinlto-cache")
    message(STATUS "xc2_rt: Clang ThinLTO enabled (nxrt, nxrt_gfx, nxrt_game_xc2ns2_core, xc2_rt)")
endif()

# BLD-03: opt-in Clang PGO across the 4 core runtime targets (off | generate | use; default off).
# Reference (earliest visible): metrist38/fefw-recomp@e7f9911 (2026-11-27); Aionios 45e3d26 (2026-12-09).
set(XC2_PGO "off" CACHE STRING "Runtime PGO mode: off, generate, or use")
set(XC2_PGO_PROFILE "" CACHE PATH "PGO profile dir (generate) or merged .profdata file (use)")
string(TOLOWER "${XC2_PGO}" _xc2_pgo_mode)
if(NOT _xc2_pgo_mode STREQUAL "off")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "XC2_PGO=${XC2_PGO} requires Clang (clang-cl + lld-link)")
    endif()
    if(_xc2_pgo_mode STREQUAL "generate")
        set(_pgo_dir "${XC2_PGO_PROFILE}")
        if(NOT _pgo_dir)
            set(_pgo_dir "${CMAKE_CURRENT_BINARY_DIR}/pgo-raw")
        endif()
        file(MAKE_DIRECTORY "${_pgo_dir}")
        foreach(_pgo_tgt IN ITEMS nxrt nxrt_gfx nxrt_game_xc2ns2_core xc2_rt)
            if(TARGET ${_pgo_tgt})
                target_compile_options(${_pgo_tgt} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-generate=${_pgo_dir}>)
            endif()
        endforeach()
        # On Windows clang-cl + lld-link, link the Clang profile runtime library explicitly for shared DLLs.
        get_filename_component(_clang_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_filename_component(_clang_root "${_clang_bin}" DIRECTORY)
        file(GLOB _prof_rt_cands "${_clang_root}/lib/clang/*/lib/windows/clang_rt.profile-x86_64.lib")
        if(NOT _prof_rt_cands)
            message(FATAL_ERROR "XC2_PGO=generate: clang_rt.profile-x86_64.lib not found under ${_clang_root}/lib/clang")
        endif()
        list(GET _prof_rt_cands 0 _prof_rt_lib)
        target_link_libraries(xc2_rt PRIVATE "${_prof_rt_lib}")
        target_compile_definitions(xc2_rt PRIVATE XC2_PGO_GENERATE=1)
        message(STATUS "xc2_rt: Clang PGO GENERATE enabled -> ${_pgo_dir} (rt: ${_prof_rt_lib})")
    elseif(_xc2_pgo_mode STREQUAL "use")
        if(NOT XC2_PGO_PROFILE OR NOT EXISTS "${XC2_PGO_PROFILE}")
            message(FATAL_ERROR "XC2_PGO=use requires an existing .profdata file via -DXC2_PGO_PROFILE=...")
        endif()
        foreach(_pgo_tgt IN ITEMS nxrt nxrt_gfx nxrt_game_xc2ns2_core xc2_rt)
            if(TARGET ${_pgo_tgt})
                target_compile_options(${_pgo_tgt} PRIVATE
                    $<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-use=${XC2_PGO_PROFILE}>
                    $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-profile-instr-unprofiled>
                    $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-profile-instr-out-of-date>)
            endif()
        endforeach()
        message(STATUS "xc2_rt: Clang PGO USE enabled <- ${XC2_PGO_PROFILE}")
    else()
        message(FATAL_ERROR "Unknown XC2_PGO mode '${XC2_PGO}' (expected off, generate, or use)")
    endif()
endif()
