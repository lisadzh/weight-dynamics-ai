"""Grant or revoke the admin role for an existing account from the server CLI."""

import argparse

from sqlalchemy import select

from weight_dynamics.db.models import User
from weight_dynamics.db.session import SessionFactory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grant", "revoke"))
    parser.add_argument("email")
    args = parser.parse_args()
    with SessionFactory.begin() as session:
        email = args.email.strip().lower()
        user = session.scalar(select(User).where(User.email == email).with_for_update())
        if user is None:
            parser.exit(1, "Account not found. Register the account first.\n")
        if args.action == "grant" and not user.is_active:
            parser.exit(1, "Cannot grant the role to an inactive account.\n")
        updated_role = args.action == "grant"
        if updated_role != user.is_admin:
            user.is_admin = updated_role
            user.access_token_version += 1
    print("Administrator access updated.")


if __name__ == "__main__":
    main()
