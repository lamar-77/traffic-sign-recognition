import os # To work with file paths
import numpy as np # To work with arrays
import streamlit as st # To build the web page
from PIL import Image # To open and process images
from tensorflow import keras # To load the trained model

# 1- Page settings
st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦") # To set the browser tab title and icon

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # To get the folder of this file
CONFIDENCE_LIMIT = 0.80 # To set the minimum confidence we trust (we will tune it after testing)


CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
    "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons",
] # To convert the class number into the sign name (43 names, in order of ClassId)

@st.cache_resource # To load the model only once, not every time the page reruns
def load_model():
    model_path = os.path.join(BASE_DIR, "traffic_sign_model.keras") # To find the model next to this file
    return keras.models.load_model(model_path) # To load the trained model

model = load_model() # To get the model

# 2- Banner
st.markdown("""
<style>
.banner {background: linear-gradient(90deg, #E63946, #F4A261); padding: 28px; border-radius: 18px; text-align: center;}
.banner h1 {color: white; margin: 0; font-size: 2.2rem;}
.banner p {color: white; margin: 6px 0 0 0;}
</style>
<div class="banner">
    <h1>🚦 Traffic Sign Recognition</h1>
    <p>Show the AI a German traffic sign and it will tell you what it is</p>
</div>
""", unsafe_allow_html=True) # To show a colorful banner at the top

# 3- Side panel
with st.sidebar: # To put things in the side panel
    st.header("About") # To add a title to the side panel
    st.write("A CNN trained on the GTSRB dataset (43 classes of German traffic signs).") # To explain the model
    st.metric("Test accuracy", "94.59%") # To show the final test accuracy
    st.metric("Classes", "43") # To show the number of classes
    st.caption("Tip: use a close-up photo of one sign. The model cannot find a sign inside a whole street photo.") # To explain the limit

# 4- Get the image
tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Camera"]) # To give two ways to add an image

with tab_upload: # To fill the first tab
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"]) # To let the user upload an image

with tab_camera: # To fill the second tab
    photo = st.camera_input("Take a photo of a sign") # To let the user take a photo

file = uploaded if uploaded is not None else photo # To use whichever image was given

# 5- Predict and show the result
if file is not None:
    image = Image.open(file).convert("RGB") # To use the same color mode as training
    x = np.array(image.resize((32, 32))) # To resize it to the same size as training
    x = x.astype(np.float32) / 255 # To normalize the pixels like training
    x = np.expand_dims(x, axis=0) # To add the batch dimension (the model expects many images)

    probs = model.predict(x, verbose=0)[0] # To get the 43 probabilities for this image
    top3 = np.argsort(probs)[::-1][:3] # To get the 3 classes with the highest probability
    best_id = top3[0] # To get the class number of the best guess
    best_prob = probs[best_id] # To get the confidence of the best guess

    col1, col2 = st.columns(2) # To split the page into two columns

    with col1: # To fill the left column
        st.image(image, caption="Your image", width=220) # To show the uploaded image

    with col2: # To fill the right column
        ref_path = os.path.join(BASE_DIR, "assets", "meta", f"{best_id}.png") # To find the reference image of the best guess
        if os.path.exists(ref_path): # To show it only if the file exists
            st.image(ref_path, caption="Closest reference sign", width=160) # To show the reference sign

    if best_prob >= CONFIDENCE_LIMIT: # To check if the model is confident
        st.success(f"This looks like: {CLASS_NAMES[best_id]}") # To show the prediction
    else:
        st.warning("I'm not sure about this image. It may not be one of the 43 supported signs.") # To warn the user

    st.subheader("Top 3 guesses") # To add a title for the guesses
    for i in top3: # To show the 3 best predictions
        st.write(f"**{CLASS_NAMES[i]}**") # To show the sign name
        st.progress(float(probs[i]), text=f"{probs[i] * 100:.1f}%") # To draw a bar with the confidence

#st.divider() # To draw a line at the bottom
st.caption("© 2026") # To add a simple footer with year