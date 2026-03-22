# import streamlit as st
# from PIL import Image
# import torch
# from torchvision import transforms, models
# import google.generativeai as genai
# import os
# import json

# # -------------------------------
# # Config
# # -------------------------------
# MODEL_PATH = "models/plastic_type_6classes.pth"
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# classes = ["PET","HDPE","PVC","LDPE","PP","PS"]

# # -------------------------------
# # Load type model
# # -------------------------------
# model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
# model.fc = torch.nn.Linear(model.fc.in_features, len(classes))

# if os.path.exists(MODEL_PATH):
#     model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
# else:
#     st.error(f"Error: Custom model weights not found at {MODEL_PATH}.")
#     st.stop()
    
# model.to(device)
# model.eval()

# # -------------------------------
# # Image transform
# # -------------------------------

# transform = transforms.Compose([
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# ])

# # -------------------------------
# # Configure Gemini
# # -------------------------------

# genai.configure(api_key="AIzaSyBy2KLH06FHs9AQ4sGx72ctvC_17vLuTN4")
# MODEL_NAME = "gemini-2.5-flash"

# # -------------------------------
# # Streamlit UI
# # -------------------------------
# # -------------------------------
# # Streamlit UI
# # -------------------------------
# st.title("Plastic Recycling Optimization Assistant")

# uploaded_file = st.file_uploader("Upload a plastic image", type=["jpg","jpeg","png"])

# if uploaded_file:
#     image = Image.open(uploaded_file).convert("RGB")
#     st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
#     st.image(image, caption="Uploaded Image", width=350)
#     st.markdown("</div>", unsafe_allow_html=True)


#     # -------------------------------
#     # Predict plastic type (PyTorch model)
#     # -------------------------------
#     img_tensor = transform(image).unsqueeze(0).to(device)
#     with torch.no_grad():
#         outputs = model(img_tensor)
#         _, pred_idx = torch.max(outputs, 1)
#         model_prediction = classes[pred_idx.item()]

#     # -------------------------------
#     # Prompt Gemini for optimized recycling
#     # -------------------------------
#     # prompt = f"""
#     # You are an expert recycling assistant.
#     # The model predicted the plastic type as {model_prediction}.
#     # Analyze the uploaded image and:

#     # 1. Confirm or correct the plastic type (choose from: PET, HDPE, LDPE, PP, PS, PVC, Other)
#     # 2. Identify the object type (choose from: bottle, cup, bag, container, wrapper, tray)
#     # 3. Suggest practical ways this item can be **reused or repurposed**
#     # 4. If reuse is not feasible, suggest detailed **recycling steps**.

#     # Respond only in JSON format like:
#     # {{
#     #     "plastic_type": "...",
#     #     "object_type": "...",
#     #     "reuse_suggestions": "...",
#     #     "recycling_instructions": "..."
#     # }}
#     # """
#     prompt = f"""
#     You are an expert recycling assistant.
#     The model predicted the plastic type as {model_prediction}.
#     Analyze the uploaded image and:

#     1. Confirm or correct the plastic type (choose from: PET, HDPE, LDPE, PP, PS, PVC, Other)
#     2. Identify the object type (choose from: bottle, cup, bag, container, wrapper, tray)
#     3. Suggest practical ways this item can be reused
#     4. If reuse is not feasible, suggest detailed recycling steps

#     IMPORTANT:
#     - Return reuse_suggestions as a LIST of bullet points
#     - Return recycling_instructions as a LIST of step-by-step points

#     Respond ONLY in JSON format:

#     {{
#     "plastic_type": "...",
#     "object_type": "...",
#     "reuse_suggestions": ["point1", "point2", "point3"],
#     "recycling_instructions": ["step1", "step2", "step3"]
#     }}
#     """
#     model_gemini = genai.GenerativeModel(MODEL_NAME)
    
#     try:
#         with st.spinner("Analyzing image with Gemini for optimized recycling guidance..."):
#             response = model_gemini.generate_content(contents=[prompt, image])
        
#         result_text = response.text.strip().replace("```json", "").replace("```", "")
#         result_json = json.loads(result_text)

#         final_plastic_type = result_json.get("plastic_type", model_prediction)
#         object_type = result_json.get("object_type", "Unknown")
#         reuse_suggestions = result_json.get("reuse_suggestions", "No reuse suggestions available.")
#         recycling_instructions = result_json.get("recycling_instructions", "No recycling instructions available.")

#         st.success(f"Plastic Type: **{final_plastic_type}**")
#         st.info(f"Object Type: **{object_type}**")

#         # st.subheader("Reuse / Repurpose Suggestions")
#         # st.markdown(reuse_suggestions)

#         # st.subheader("Recycling Instructions")
#         # st.markdown(recycling_instructions)
#         st.subheader("Reuse / Repurpose Suggestions")
#         for point in reuse_suggestions:
#             st.markdown(f"- {point}")

#         st.subheader("Recycling Instructions")
#         for step in recycling_instructions:
#             st.markdown(f"- {step}")
#     except json.JSONDecodeError:
#         st.error("❌ Failed to parse LLM response into JSON.")
#         st.code(f"Raw LLM Response: {response.text}")
#     except Exception as e:
#         st.error(f"An unexpected error occurred: {e}")

import streamlit as st
from PIL import Image
import torch
from torchvision import transforms, models
import google.generativeai as genai
import os
import json

# -------------------------------
# Config
# -------------------------------
MODEL_PATH = "models/plastic_type_6classes.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ["PET","HDPE","PVC","LDPE","PP","PS"]

# -------------------------------
# Load Model
# -------------------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
else:
    st.error(f"Error: Model not found at {MODEL_PATH}")
    st.stop()

model.to(device)
model.eval()

# -------------------------------
# Image Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------------------------------
# Gemini Config
# -------------------------------
genai.configure(api_key="AIzaSyBy2KLH06FHs9AQ4sGx72ctvC_17vLuTN4")
MODEL_NAME = "gemini-2.5-flash-lite"

# -------------------------------
# UI
# -------------------------------
st.title("Plastic Recycling Optimization Assistant")

uploaded_file = st.file_uploader("Upload a plastic image", type=["jpg","jpeg","png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
    st.image(image, caption="Uploaded Image", width=350)
    st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------
    # Prediction
    # -------------------------------
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred_idx = torch.max(outputs, 1)

    model_prediction = classes[pred_idx.item()]

    # -------------------------------
    # Gemini Prompt (Reuse Priority)
    # -------------------------------
    prompt = f"""
    You are an expert in sustainable waste management.

    Model predicted: {model_prediction}

    PRIORITY: Focus on reuse first.

    Tasks:
    1. Confirm plastic type (PET, HDPE, LDPE, PP, PS, PVC, Other)
    2. Identify object (bottle, cup, bag, container, wrapper, tray)
    3. Give 4-6 reuse ideas (MOST IMPORTANT)
    4. Only if reuse not possible, give recycling steps

    Return JSON:

    {{
        "plastic_type": "...",
        "object_type": "...",
        "reuse_suggestions": ["idea1","idea2","idea3"],
        "recycling_instructions": ["step1","step2"]
    }}
    """

    model_gemini = genai.GenerativeModel(MODEL_NAME)

    try:
        with st.spinner("Analyzing..."):
            response = model_gemini.generate_content(
                contents=[prompt, image],
                generation_config={"response_mime_type": "application/json"}
            )

        result_json = json.loads(response.text)

        final_plastic_type = result_json.get("plastic_type", model_prediction)
        object_type = result_json.get("object_type", "Unknown")
        reuse_suggestions = result_json.get("reuse_suggestions", [])
        recycling_instructions = result_json.get("recycling_instructions", [])

        # -------------------------------
        # Display (Minimal like yours)
        # -------------------------------
        st.success(f"Plastic Type: **{final_plastic_type}**")
        st.info(f"Object Type: **{object_type}**")

        st.subheader("Reuse Suggestions")
        if isinstance(reuse_suggestions, list):
            for idea in reuse_suggestions:
                st.markdown(f"- {idea}")
        else:
            st.markdown(reuse_suggestions)

        st.subheader("Recycling Instructions")
        if isinstance(recycling_instructions, list):
            for step in recycling_instructions:
                st.markdown(f"- {step}")
        else:
            st.markdown(recycling_instructions)

    except json.JSONDecodeError:
        st.error("Failed to parse JSON")
        st.code(response.text)

    except Exception as e:
        st.error(f"Error: {e}")