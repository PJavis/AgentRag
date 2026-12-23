"""User administration from the server's own shell."""
from __future__ import annotations

import asyncio

import typer
from rich.console import Console

app = typer.Typer(help="Manage user accounts.", no_args_is_help=True)
console = Console()


@app.callback()
def _users() -> None:
    """Manage user accounts."""


@app.command("make-admin")
def make_admin(email: str = typer.Argument(..., help="Email of an existing account")):
    """Give an existing account admin rights."""
    from src.agentrag.adapter.auth_service import make_admin as promote

    if not asyncio.run(promote(email)):
        console.print(f"[red]✗[/red] No account with email {email}. Sign up first.")
        raise typer.Exit(1)
    console.print(f"[green]✓[/green] {email} is an admin. Log in again to use it.")
