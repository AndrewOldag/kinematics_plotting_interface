from typing import List, Optional
import io
import os
import shutil
import tempfile
import zipfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.analysis.core import run_analysis


app = FastAPI(title="Kinematics Analysis API")

# Adjust origins as needed (frontend dev server runs on 5173 by default for Vite)
origins = [
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> dict:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze_data(
    zip_file: Optional[UploadFile] = File(default=None),
    csv_files: Optional[List[UploadFile]] = File(default=None),
) -> dict:
    """
    Accept either:
    - a single ZIP file containing CSVs, or
    - one or more CSV files uploaded directly.

    Returns a JSON object with velocity and REGR profiles as simple x/y series.
    """
    if zip_file is None and not csv_files:
        raise HTTPException(
            status_code=400,
            detail="Please provide either a zip file or one or more CSV files.",
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_paths: List[str] = []

        # Handle zipped folder of CSVs
        if zip_file is not None:
            if not zip_file.filename.lower().endswith(".zip"):
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded archive must have a .zip extension.",
                )

            raw_bytes = await zip_file.read()
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    for name in zf.namelist():
                        if not name.lower().endswith(".csv"):
                            continue

                        dest_path = os.path.join(tmpdir, os.path.basename(name))
                        with zf.open(name) as src, open(dest_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        csv_paths.append(dest_path)
            except zipfile.BadZipFile as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid zip archive: {exc}",
                ) from exc

        # Handle directly-uploaded CSV files (simulating a folder)
        if csv_files:
            for csv_file in csv_files:
                if not csv_file.filename.lower().endswith(".csv"):
                    # Skip non-CSV files rather than failing the whole request
                    continue

                dest_path = os.path.join(tmpdir, os.path.basename(csv_file.filename))
                content = await csv_file.read()
                with open(dest_path, "wb") as out_f:
                    out_f.write(content)
                csv_paths.append(dest_path)

        if not csv_paths:
            raise HTTPException(
                status_code=400,
                detail="No CSV files found in the uploaded content.",
            )

        try:
            result = run_analysis(csv_paths)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(
                status_code=422,
                detail=f"Analysis failed: {e!s}",
            ) from e

    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

