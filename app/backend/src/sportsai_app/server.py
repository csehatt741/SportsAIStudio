import argparse
from pathlib import Path

import uvicorn
from dotenv import load_dotenv


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run the SportsAI Studio FastAPI server.")
  parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
  parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
  parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file to load before starting")
  return parser


def main() -> None:
  args = build_parser().parse_args()

  if args.env_file is not None:
    if not args.env_file.is_file():
      raise SystemExit(f"Environment file not found: {args.env_file}")
    load_dotenv(args.env_file, override=False)

  uvicorn.run("sportsai_app.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
  main()
