#!/usr/bin/env python3
"""Guru — Graph-based reasoning engine.

Usage:
    guru serve              # Start the API server
    guru serve --port 8080  # Custom port
    guru serve --db ~/brain # Custom brain path
"""

from guru.api.app import main

if __name__ == "__main__":
    main()
