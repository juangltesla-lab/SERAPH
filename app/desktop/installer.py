"""Instalador y desinstalador reversible de SERAPH Desktop / Workspace en Windows (nivel usuario)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .app_desktop import build_seraph_tray_image
from .runtime import default_desktop_state_dir

TASK_NAME = "SERAPH Desktop Autostart"


def generate_seraph_ico(dest_path: Path | None = None) -> Path:
    """Genera archivo `.ico` multi-resolución para accesos directos de Windows."""
    out = Path(dest_path or (default_desktop_state_dir() / "seraph.ico"))
    out.parent.mkdir(parents=True, exist_ok=True)
    base = build_seraph_tray_image(256)
    base.save(
        str(out),
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return out


def _resolve_pythonw() -> Path:
    exe = Path(sys.executable)
    pw = exe.with_name("pythonw.exe")
    return pw if pw.is_file() else exe


def write_vbs_launcher(repo_root: Path, *, mode: str = "desktop", state_dir: Path | None = None) -> Path:
    """Crea lanzador `.vbs` sin ventana de consola para SERAPH Desktop, Workspace o Autostart."""
    sdir = Path(state_dir or default_desktop_state_dir())
    sdir.mkdir(parents=True, exist_ok=True)
    py_exe = _resolve_pythonw()
    flags = "--workspace" if mode == "workspace" else ("--minimized" if mode == "autostart" else "")
    cmd = f'"{py_exe}" -m app.desktop.app_desktop {flags}'.strip()
    suffix = "Workspace" if mode == "workspace" else ("Autostart" if mode == "autostart" else "Desktop")
    vbs_path = sdir / f"Launch_SERAPH_{suffix}.vbs"
    repo_esc = str(repo_root).replace('"', '""')
    cmd_esc = cmd.replace('"', '""')
    content = (
        'Set sh = CreateObject("WScript.Shell")\n'
        f'sh.CurrentDirectory = "{repo_esc}"\n'
        f'sh.Run "{cmd_esc}", 0, False\n'
    )
    vbs_path.write_text(content, encoding="utf-8")
    return vbs_path


def create_windows_shortcut(
    *,
    shortcut_path: Path,
    target_path: Path,
    arguments: str = "",
    working_dir: Path | None = None,
    icon_path: Path | None = None,
    description: str = "SERAPH Scientific Intelligence System",
) -> Path:
    import base64

    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    def _ps_q(val: str) -> str:
        return "'" + str(val).replace("'", "''") + "'"

    lines = [
        "$ws = New-Object -ComObject WScript.Shell",
        f"$sc = $ws.CreateShortcut({_ps_q(str(shortcut_path))})",
        f"$sc.TargetPath = {_ps_q(str(target_path))}",
        f"$sc.Arguments = {_ps_q(str(arguments))}",
        f"$sc.WorkingDirectory = {_ps_q(str(working_dir or target_path.parent))}",
        f"$sc.Description = {_ps_q(str(description))}",
    ]
    if icon_path:
        lines.append(f"$sc.IconLocation = {_ps_q(str(icon_path))}")
    lines.append("$sc.Save()")
    ps_script = "; ".join(lines)
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        raise RuntimeError(f"No se pudo crear acceso directo {shortcut_path}: {res.stderr or res.stdout}")
    return shortcut_path


def build_autostart_command(repo_root: Path, *, minimized: bool = True, state_dir: Path | None = None) -> str:
    py_exe = _resolve_pythonw()
    arg = "--minimized" if minimized else ""
    vbs = write_vbs_launcher(repo_root, mode="autostart" if minimized else "desktop", state_dir=state_dir)
    if minimized:
        return f'wscript.exe //B "{vbs}"'
    return f'"{py_exe}" -m app.desktop.app_desktop {arg}'.strip()


def _startup_shortcut_path() -> Path:
    return (
        Path(os.getenv("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / "SERAPH Autostart.lnk"
    )


def install_desktop_integration(
    *,
    repo_root: Path | None = None,
    enable_autostart: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    state_dir = default_desktop_state_dir()
    ico_path = generate_seraph_ico(state_dir / "seraph.ico")
    desktop_vbs = write_vbs_launcher(root, mode="desktop", state_dir=state_dir)
    workspace_vbs = write_vbs_launcher(root, mode="workspace", state_dir=state_dir)
    autostart_vbs = write_vbs_launcher(root, mode="autostart", state_dir=state_dir)

    desktop_dir = Path(os.getenv("USERPROFILE") or Path.home()) / "Desktop"
    start_menu_dir = Path(os.getenv("APPDATA") or (Path.home() / "AppData" / "Roaming")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "SERAPH"

    shortcuts_spec = [
        (desktop_dir / "SERAPH.lnk", desktop_vbs, "SERAPH Scientific Intelligence System"),
        (desktop_dir / "SERAPH Workspace.lnk", workspace_vbs, "SERAPH + Obsidian Neural Archive (35/65)"),
        (start_menu_dir / "SERAPH.lnk", desktop_vbs, "SERAPH Scientific Intelligence System"),
        (start_menu_dir / "SERAPH Workspace.lnk", workspace_vbs, "SERAPH + Obsidian Neural Archive (35/65)"),
    ]

    created_shortcuts: list[str] = []
    wscript = Path(os.getenv("WINDIR") or r"C:\Windows") / "System32" / "wscript.exe"
    if not dry_run:
        for lnk, vbs, desc in shortcuts_spec:
            create_windows_shortcut(
                shortcut_path=lnk,
                target_path=wscript,
                arguments=f'"{vbs}"',
                working_dir=root,
                icon_path=ico_path,
                description=desc,
            )
            created_shortcuts.append(str(lnk))

    autostart_res: dict[str, Any] = {"enabled": False, "task_name": TASK_NAME, "method": "none"}
    if enable_autostart:
        tr_cmd = build_autostart_command(root, minimized=True)
        startup_lnk = _startup_shortcut_path()
        if dry_run:
            autostart_res = {
                "enabled": True,
                "dry_run": True,
                "method": "startup_folder",
                "task_name": TASK_NAME,
                "startup_shortcut": str(startup_lnk),
                "command": tr_cmd,
            }
        else:
            # Nivel usuario sin elevación: Startup Folder oficial de Windows + intento opcional schtasks si hubiera permisos
            create_windows_shortcut(
                shortcut_path=startup_lnk,
                target_path=wscript,
                arguments=f'//B "{autostart_vbs}"',
                working_dir=root,
                icon_path=ico_path,
                description="Inicio automático de SERAPH Desktop / Runtime",
            )
            autostart_res = {
                "enabled": startup_lnk.is_file(),
                "method": "startup_folder",
                "task_name": TASK_NAME,
                "startup_shortcut": str(startup_lnk),
                "command": f'wscript.exe //B "{autostart_vbs}"',
            }

    return {
        "ok": True,
        "icon": str(ico_path),
        "desktop_launcher": str(desktop_vbs),
        "workspace_launcher": str(workspace_vbs),
        "autostart_launcher": str(autostart_vbs),
        "shortcuts": created_shortcuts,
        "autostart": autostart_res,
    }


def query_autostart_status() -> dict[str, Any]:
    startup_lnk = _startup_shortcut_path()
    has_startup = startup_lnk.is_file()
    proc = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "LIST"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    has_schtask = proc.returncode == 0
    return {
        "installed": has_startup or has_schtask,
        "method": "startup_folder" if has_startup else ("schtasks" if has_schtask else "none"),
        "startup_shortcut": str(startup_lnk) if has_startup else "",
        "task_name": TASK_NAME,
        "details": "Acceso directo en Startup de usuario activo" if has_startup else (proc.stdout or proc.stderr).strip(),
    }


def uninstall_desktop_integration() -> dict[str, Any]:
    """Desinstala limpiamente el inicio automático y los accesos directos del usuario."""
    removed_shortcuts: list[str] = []
    desktop_dir = Path(os.getenv("USERPROFILE") or Path.home()) / "Desktop"
    start_menu_dir = Path(os.getenv("APPDATA") or (Path.home() / "AppData" / "Roaming")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "SERAPH"
    startup_lnk = _startup_shortcut_path()

    for p in (
        desktop_dir / "SERAPH.lnk",
        desktop_dir / "SERAPH Workspace.lnk",
        start_menu_dir / "SERAPH.lnk",
        start_menu_dir / "SERAPH Workspace.lnk",
        startup_lnk,
    ):
        if p.exists():
            p.unlink()
            removed_shortcuts.append(str(p))

    proc = subprocess.run(
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    err_lo = (proc.stderr or "").lower()
    return {
        "ok": True,
        "removed_shortcuts": removed_shortcuts,
        "autostart_removed": (not startup_lnk.exists()) and (
            proc.returncode == 0
            or "not exist" in err_lo
            or "no existe" in err_lo
            or "encontrar el archivo" in err_lo
            or "acceso denegado" in err_lo
        ),
        "output": (proc.stdout or proc.stderr).strip(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Instalador reversible SERAPH Desktop / Workspace")
    parser.add_argument("action", choices=["install", "uninstall", "status"])
    parser.add_argument("--no-autostart", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    import json

    if args.action == "install":
        print(json.dumps(install_desktop_integration(enable_autostart=not args.no_autostart, dry_run=args.dry_run), indent=2, ensure_ascii=False))
    elif args.action == "uninstall":
        print(json.dumps(uninstall_desktop_integration(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(query_autostart_status(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
