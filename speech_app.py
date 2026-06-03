import os
import librosa
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# A dictionary to translate the RAVDESS file codes into human emotions
EMOTION_MAP = {
    "01": "Neutral Balance",
    "03": "Joyous / Happy",
    "04": "Sorrow / Sad",
    "05": "Aggressive / Angry"
}

# =====================================================================
# STEP 1: EXTRACTING THE NUMERICAL ACOUSTIC THUMBPRINT (MFCC)
# =====================================================================
def extract_voice_fingerprint(file_path):
    # Load the audio file and capture its raw sound signals and frequencies
    sound_signals, sample_rate = librosa.load(file_path, res_type='scipy')
    
    # Extract 40 core Mel-Frequency Cepstral Coefficients (vocal feature elements)
    mfcc_features = librosa.feature.mfcc(y=sound_signals, sr=sample_rate, n_mfcc=40)
    
    # Take the average across the time timeline so we get a clean 40-number blueprint
    averaged_features = np.mean(mfcc_features.T, axis=0)
    
    return averaged_features

# =====================================================================
# STEP 2: LOADING FILES & TRAINING THE NEURAL BRAIN MODEL
# =====================================================================
@st.cache_resource
def train_neural_network():
    X_data = []  # This list will hold all our 40-point voice fingerprints
    y_labels = [] # This list will hold the matching emotional answers
    target_folder = "dataset"
    
    # Ensure the folder exists and isn't empty before training
    if not os.path.exists(target_folder) or len(os.listdir(target_folder)) == 0:
        return None, 0.0

    # Scan through every file inside our dataset folder
    for file_name in os.listdir(target_folder):
        if file_name.endswith(".wav"):
            # Split the filename string using hyphens to isolate the emotion code
            name_parts = file_name.split("-")
            
            if len(name_parts) >= 3:
                emotion_code = name_parts[2]
                
                # If the code matches one of our 4 tracked emotions, process it
                if emotion_code in EMOTION_MAP:
                    full_file_path = os.path.join(target_folder, file_name)
                    
                    # Run our feature extractor function to get the 40-number matrix
                    vocal_fingerprint = extract_voice_fingerprint(full_file_path)
                    
                    X_data.append(vocal_fingerprint)
                    y_labels.append(EMOTION_MAP[emotion_code])
                    
    X_array = np.array(X_data)
    y_array = np.array(y_labels)
    
    # Split the dataset: 80% to train our model, 20% held back to check its score
    X_train, X_test, y_train, y_test = train_test_split(X_array, y_array, test_size=0.2, random_state=42)
    
    # Initialize our Multi-Layer Perceptron Neural Network (the artificial brain layers)
    neural_brain = MLPClassifier(
        alpha=0.01, 
        batch_size=256, 
        hidden_layer_sizes=(200, 100), # Two layers of active digital neurons
        learning_rate='adaptive', 
        max_iter=400, 
        random_state=42
    )
    
    # Train the neural network layers by feeding it the training sets
    neural_brain.fit(X_train, y_train)
    
    # Calculate how well it performs on our unseen test files
    test_predictions = neural_brain.predict(X_test)
    accuracy_score_percentage = accuracy_score(y_test, test_predictions)
    
    return neural_brain, accuracy_score_percentage

# Initialize our background neural training sequence
trained_model, verified_accuracy = train_neural_network()

# =====================================================================
# STEP 3: CREATING THE WEB INTERFACE FOR USER INTERACTION
# =====================================================================
st.set_page_config(page_title="Vocal Emotion Recognition Engine", layout="centered")

st.title("🎙️ AI Vocal Emotion Recognition Dashboard")
st.markdown("This deep learning application processes raw human vocal frequencies to classify emotional tones.")

if trained_model is None:
    st.warning("⚠️ **Dataset Missing:** Please drag and drop your RAVDESS training `.wav` files inside your empty `dataset/` folder to kickstart model training.")
else:
    st.sidebar.success(f"🧠 **Neural Layers Operational:** Verification accuracy sits at **{verified_accuracy * 100:.2f}%**.")
    
    st.subheader("📤 Upload a Custom Voice Recording for Live Analysis:")
    uploaded_file = st.file_uploader("Choose a vocal audio recording file:", type=["wav"])
    
    if uploaded_file is not None:
        # Cache the file locally on the disk so Librosa can read its file path path smoothly
        temp_audio_filename = "live_user_vocal_sample.wav"
        with open(temp_audio_filename, "wb") as file_stream:
            file_stream.write(uploaded_file.getbuffer())
            
        # Display an interactive audio playback bar on the webpage
        st.audio(uploaded_file, format="audio/wav")
        
        if st.button("Process Audio Waves", type="primary"):
            with st.spinner("Extracting structural vocal pitch profiles..."):
                # Run the newly uploaded voice file through our fingerprint extractor
                live_features = extract_voice_fingerprint(temp_audio_filename)
                formatted_input_data = live_features.reshape(1, -1)
                
                # Pass the fingerprint to our trained network to calculate the answer
                predicted_emotion = trained_model.predict(formatted_input_data)[0]
                probability_list = trained_model.predict_proba(formatted_input_data)[0]
                highest_confidence = np.max(probability_list)
                
                st.markdown("---")
                st.subheader(f"Identified Emotional State: **{predicted_emotion}**")
                st.info(f"🧬 **Acoustic Wave Pattern Match Certainty Score:** {highest_confidence * 100:.2f}%")
                
                # Safely delete our temporary tracking file from disk
                if os.path.exists(temp_audio_filename):
                    os.remove(temp_audio_filename)