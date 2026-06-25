from fastapi import FastAPI, UploadFile, File, Request, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import openpyxl
from pathlib import Path
from final_agentic import run_recommendation
from database import init_db, save_result, get_history, clear_history

app = FastAPI(title="Course Recommendation Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(
    directory=str(BASE_DIR / "frontend" / "templates")
)

os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Initialise DB on startup
init_db()


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/upload")
async def upload_excel(
    file: UploadFile = File(...),
    training_catalog: UploadFile = File(...),
    common_context: str = Form("")
):
    # Validate file type
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only .xlsx or .xls files are accepted.")
    if not training_catalog.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(
            status_code=400,
            detail="Training catalog file must be .xlsx or .xls"
        )
    input_path      = f"uploads/{file.filename}"
    output_filename = f"recommended_{file.filename}"
    output_path     = f"outputs/{output_filename}"

    # Save uploaded file to disk
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    catalog_path = f"uploads/{training_catalog.filename}"

    with open(catalog_path, "wb") as buffer:
        shutil.copyfileobj(training_catalog.file, buffer)

    # Count rows (employees) for history — row 1 is header
    try:
        wb = openpyxl.load_workbook(input_path, read_only=True)
        ws = wb.active
        total_employees = max(0, ws.max_row - 1)
        wb.close()
    except Exception:
        total_employees = 0

    # Run the recommendation pipeline
    run_recommendation(input_path, catalog_path, output_path, common_context=common_context)

    # Confirm the output file was created
    if not os.path.exists(output_path):
        save_result(file.filename, total_employees, output_filename, status="failed")
        raise HTTPException(status_code=500, detail="Processing completed but output file was not found.")

    # Persist to history DB
    save_result(file.filename, total_employees, output_filename, status="success")

    # Return the Excel file as a binary download
    return FileResponse(
        path=output_path,
        filename="employee_learning_recommendations.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": "attachment; filename=employee_learning_recommendations.xlsx"
        }
    )


@app.get("/history")
async def history():
    rows = get_history()
    return JSONResponse({"history": rows})


@app.delete("/history/clear")
async def clear():
    clear_history()
    return JSONResponse({"status": "cleared"})


@app.get("/download/{filename}")
async def download_past(filename: str):
    """Re-download a previously generated output file from history."""
    safe_name = os.path.basename(filename)          # prevent path traversal
    path = f"outputs/{safe_name}"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found. It may have been deleted from disk.")
    return FileResponse(
        path=path,
        filename="employee_learning_recommendations.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=employee_learning_recommendations.xlsx"}
    )
