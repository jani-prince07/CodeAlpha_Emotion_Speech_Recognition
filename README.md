# CodeAlpha: Speech Emotion Recognition Deep Learning Engine

An advanced speech signal processing application engineered to classify human emotional indicators by evaluating acoustic waveforms.

## Framework Operations Pipeline
1. **Signal Processing Engine:** Streams voice clips into the Librosa module to map raw amplitude values.
2. **Feature Engineering Core:** Extracts 40 Mel-Frequency Cepstral Coefficients (MFCCs) to generate a unique vocal thumbprint.
3. **Classification Network:** Feeds feature arrays into a Multi-Layer Perceptron (MLP) Artificial Neural Network model.

## Local Installation Setup & Launch Guide
1. Ensure your system has Python 3.10+ installed natively.
2. Run your terminal console instructions directly within your target project directory:

```bash
# Clean install necessary operational libraries
pip install -r requirements.txt

# Fire up the interactive server interface environment
streamlit run speech_app.py