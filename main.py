import os
import json
import base64
from io import BytesIO
from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import anthropic
import uvicorn
from PIL import Image

app = FastAPI()
templates = Jinja2Templates(directory=".")

def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default if default is not None else []

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/products")
async def get_products():
    products = load_json("data/products.json", [])
    return {"products": products}

@app.post("/verify-return")
async def verify_return(
    product_id: str = Form(...),
    return_file: UploadFile = File(...)
):
    try:
        # Load product data
        products = load_json("data/products.json", [])
        selected_product = next((p for p in products if p["id"] == product_id), None)
        
        if not selected_product:
            raise HTTPException(status_code=404, detail="Product not found")

        # Process uploaded image
        image_data = await return_file.read()
        image = Image.open(BytesIO(image_data))
        
        # Convert to base64 for Claude
        buffer = BytesIO()
        image.save(buffer, format='JPEG')
        image_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Call Claude API for analysis
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        
        system_prompt = f"""You are a Bath Royale return verification specialist analyzing returned items against original orders.

Original Product: {selected_product['name']}
Description: {selected_product['description']}
Expected Components: {', '.join(selected_product['components'])}
Typical Issues: {', '.join(selected_product.get('typical_issues', []))}

Compare the return photo to the original product specifications. Identify:
1. Missing components or hardware
2. Wrong items (different product entirely)
3. Damage or defects
4. Size/finish mismatches

Generate a professional Amazon Seller Central dispute ticket if discrepancies found. Include:
- Clear issue summary
- Evidence from photo analysis
- Requested reimbursement justification
- Professional tone suitable for Amazon support

If no issues found, confirm the return is legitimate."""

        message = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-3-sonnet-20241022"),
            max_tokens=2000,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Analyze this return photo for product: {selected_product['name']}"
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64
                            }
                        }
                    ]
                }
            ]
        )

        analysis_result = message.content[0].text

        return JSONResponse({
            "success": True,
            "product": selected_product,
            "analysis": analysis_result,
            "filename": return_file.filename
        })

    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": f"Analysis failed: {str(e)}"
        }, status_code=500)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)