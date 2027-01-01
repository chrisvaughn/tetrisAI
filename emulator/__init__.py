"""Emulator integration package.

`FCEUXEmulator` is intentionally NOT imported here: it pulls in macOS-only capture
deps (Quartz/ScreenCaptureKit), so importing the package would break on the Linux training
box and in pure-Python unit tests. Import it directly where needed:

    from emulator.fceux import FCEUXEmulator

This keeps platform-neutral modules (nes_orientation, nes_targeting) importable anywhere.
"""
