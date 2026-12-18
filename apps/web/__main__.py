from pathlib import Path

import uvicorn

if __name__ == "__main__":
    source_dir = Path(__file__).resolve().parents[2] / "src"
    uvicorn.run(
        "apps.web.app:app",
        host="127.0.0.1",
        port=8000,
        app_dir=str(source_dir) if (source_dir / "harness" / "__init__.py").is_file() else None,
    )

