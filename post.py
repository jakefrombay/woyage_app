from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import openai
import os

# Initialize FastAPI app
app = FastAPI()

# Configure OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

# Request body schema
class InterviewRequest(BaseModel):
    question: str
    answer: str
    role: Optional[str] = None
    interview_type: Optional[List[str]] = None

# Response schema
class FollowUpResponse(BaseModel):
    result: str
    message: str
    data: dict

@app.post("/interview/generate-followups", response_model=FollowUpResponse)
async def generate_followups(request: InterviewRequest):
    print("=== Incoming Request Body ===")
    print(request.json() if hasattr(request, "json") else request.dict())
    print("=============================")

    if not request.question or not request.answer:
        return {
            "result": "error",
            "message": "Both question and answer are required.",
            "data": {}
        }

    system_prompt = (
        "You are an expert technical interviewer. "
        "Generate 1-2 concise, relevant follow-up questions "
        "that dig deeper into the candidate’s answer. "
        "Provide a brief rationale for each."
    )

    user_prompt = f"""
    Interview Question: {request.question}
    Candidate Answer: {request.answer}
    Role: {request.role or "Not specified"}
    Interview Type: {", ".join(request.interview_type) if request.interview_type else "General"}
    """

    # --- Log the prompts before sending to OpenAI ---
    print("=== OpenAI Request ===")
    print("System Prompt:\n", system_prompt)
    print("User Prompt:\n", user_prompt)
    print("=====================")

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=250,
            temperature=0.7,
        )

        # --- Log the raw OpenAI response ---
        print("=== OpenAI Response ===")
        print(response)
        print("=======================")

        output = response["choices"][0]["message"]["content"].strip()

        return {
            "result": "success",
            "message": "Follow-up question generated.",
            "data": {
                "followup_question": output
            }
        }

    except Exception as e:
        return {
            "result": "error",
            "message": f"Error generating follow-ups: {str(e)}",
            "data": {}
        }
