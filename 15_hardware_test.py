"""STEP 15: check the alert outputs on the Raspberry Pi (Table 4.15, row 9).

Run on the Pi from the project folder.

  Parts not here yet? Test the stand-ins (board LED and a beep through the audio jack):
      python 15_hardware_test.py --only board_led jack_beep

  Once the buzzer, LED and motor are wired (Figure 3.4):
      python 15_hardware_test.py --only buzzer led motor

  Everything:
      python 15_hardware_test.py

Each output is switched on for 2 seconds. Answer y or n for what you saw or heard.
Results are added to outputs/hardware_test.json, so you can test parts on different days.
"""
import argparse
import json
import time
from datetime import datetime

import config as C

GPIO_PARTS = {"buzzer": (C.BUZZER_PIN, "Did the buzzer sound?"),
              "led": (C.LED_PIN, "Did the LED light up?"),
              "motor": (C.MOTOR_PIN, "Did the motor vibrate?")}
STAND_INS = {"board_led": "Did the green ACT LED on the Pi stay on?",
             "jack_beep": "Did you hear beeps from the earphones or speaker?"}


def run_gpio(name):
    from gpiozero import OutputDevice  # only present on the Pi
    pin, question = GPIO_PARTS[name]
    device = OutputDevice(pin)
    input(f"\n{name.upper()} on GPIO{pin}. Press Enter to switch it on for 2 s...")
    started = time.perf_counter()
    device.on()
    switch_ms = (time.perf_counter() - started) * 1000
    time.sleep(2)
    device.off()
    device.close()
    return question, {"gpio": pin, "switch_on_ms": round(switch_ms, 3), "stand_in": False}


def run_board_led():
    from drowsy.edge import BoardLed
    led = BoardLed()
    if not led.ok:
        raise RuntimeError("board LED not writable, see the message above")
    input("\nBOARD LED (green ACT). Press Enter to switch it on for 2 s...")
    started = time.perf_counter()
    led.set(True)
    switch_ms = (time.perf_counter() - started) * 1000
    time.sleep(2)
    led.close()
    return STAND_INS["board_led"], {"switch_on_ms": round(switch_ms, 3), "stand_in": True}


def run_jack_beep(device):
    from drowsy.edge import jack_beep_player
    play = jack_beep_player(device)
    input("\nAUDIO JACK BEEP. Plug in earphones or a speaker, then press Enter for 3 beeps...")
    started = time.perf_counter()
    for _ in range(3):
        play()
        time.sleep(0.15)
    total_ms = (time.perf_counter() - started) * 1000
    return STAND_INS["jack_beep"], {"three_beeps_ms": round(total_ms, 1), "stand_in": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=[*GPIO_PARTS, *STAND_INS],
                    default=[*GPIO_PARTS, *STAND_INS])
    ap.add_argument("--audio-device", default=None)
    args = ap.parse_args()

    out = C.OUT_DIR / "hardware_test.json"
    results = json.loads(out.read_text()) if out.exists() else {"tests": []}
    for name in args.only:
        try:
            if name in GPIO_PARTS:
                question, info = run_gpio(name)
            elif name == "board_led":
                question, info = run_board_led()
            else:
                question, info = run_jack_beep(args.audio_device)
        except Exception as err:
            print(f"{name}: could not run ({type(err).__name__}: {err})")
            continue
        ok = input(f"{question} [y/n] ").strip().lower().startswith("y")
        results["tests"].append({"output": name, "passed": ok,
                                 "date": datetime.now().isoformat(timespec="seconds"), **info})
        print("PASS" if ok else "FAIL")

    C.OUT_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
