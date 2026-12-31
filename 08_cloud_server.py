"""STEP 8: the cloud server with the admin and driver dashboards.

First time only, create an admin account (you will be asked for a password):
  python 08_cloud_server.py add-user --username admin --role admin

Start the server:
  $env:DROWSY_API_KEY="a-long-random-device-key"     # devices use this key to upload
  python 08_cloud_server.py

Open http://127.0.0.1:5000 and log in. Admins can create driver accounts from the dashboard.
On a real server, run it behind HTTPS so passwords and the device key are not sent in plain text.
"""
import argparse
import getpass
import os
import secrets

import config as C
from drowsy.cloud_app import add_user, count_admins, create_app, load_lstm_predictor


def secret_key():
    """Signs login cookies. Kept in a file so logins survive a server restart."""
    if os.environ.get("DROWSY_SECRET_KEY"):
        return os.environ["DROWSY_SECRET_KEY"]
    path = C.OUT_DIR / "secret_key.txt"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--db", default=str(C.OUT_DIR / "cloud.db"))
    sub = ap.add_subparsers(dest="command")
    user = sub.add_parser("add-user", help="create a login account")
    user.add_argument("--username", required=True)
    user.add_argument("--role", choices=["admin", "driver"], required=True)
    user.add_argument("--driver", help="for driver accounts: the driver ID their data uses, e.g. P01")
    args = ap.parse_args()
    C.OUT_DIR.mkdir(exist_ok=True)

    if args.command == "add-user":
        password = getpass.getpass("Password (at least 8 characters, not shown): ")
        if password != getpass.getpass("Repeat password: "):
            raise SystemExit("The passwords did not match.")
        try:
            add_user(args.db, args.username, password, args.role, args.driver)
        except ValueError as err:
            raise SystemExit(str(err))
        print(f"Created {args.role} account {args.username}.")
        return

    key = os.environ.get("DROWSY_API_KEY")
    if not key:
        key = secrets.token_urlsafe(24)
        print(f"DROWSY_API_KEY is not set. Temporary device key for this run: {key}")
    if count_admins(args.db) == 0:
        print("No admin account yet. Stop the server and run:\n"
              "  python 08_cloud_server.py add-user --username admin --role admin")
    create_app(args.db, key, load_lstm_predictor(), secret_key()).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
