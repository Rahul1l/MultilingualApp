import streamlit as st
import yt_dlp
import tempfile
import os
from transformers import pipeline
from gtts import gTTS
from moviepy.editor import AudioFileClip

# ---------------- Streamlit Config ----------------
st.set_page_config(page_title="🎥 Multilingual Translator", layout="wide")

# ---------------- Supported Languages ----------------
HF_MODELS = {
    "Hindi": "Helsinki-NLP/opus-mt-en-hi",
    "Bengali": "Helsinki-NLP/opus-mt-en-bn",
    "Telugu": "Helsinki-NLP/opus-mt-en-te",
    "Marathi": "Helsinki-NLP/opus-mt-en-mr",
    "Tamil": "Helsinki-NLP/opus-mt-en-ta",
    "Gujarati": "Helsinki-NLP/opus-mt-en-gu",
    "Kannada": "Helsinki-NLP/opus-mt-en-kn",
    "Malayalam": "Helsinki-NLP/opus-mt-en-ml",
    "Punjabi": "Helsinki-NLP/opus-mt-en-pa",
    "Urdu": "Helsinki-NLP/opus-mt-en-ur",
    "English": None
}

GTTS_LANG_MAP = {
    "English": "en",
    "Hindi": "hi",
    "Bengali": "bn",
    "Telugu": "te",
    "Marathi": "mr",
    "Tamil": "ta",
    "Gujarati": "gu",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Punjabi": "pa",
    "Urdu": "ur"
}

# ---------------- Futuristic UI ----------------
st.markdown("""
<style>
.stButton>button {
    background: linear-gradient(90deg, #00ffff, #ff00ff);
    color: white;
    font-weight: bold;
    border-radius: 12px;
    padding: 10px 25px;
    box-shadow: 0 0 10px #00ffff, 0 0 20px #ff00ff;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 15px #00ffff, 0 0 30px #ff00ff;
}
.futuristic-box {
    background: rgba(0, 0, 0, 0.5);
    border: 2px solid #00ffff;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 0 20px #00ffff;
    backdrop-filter: blur(10px);
    color: white;
    margin-bottom: 20px;
}
h1 {
    color:#00ffff; 
    text-shadow: 0 0 5px #00ffff, 0 0 10px #ff00ff;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1>🎥 Multilingual Translator</h1>', unsafe_allow_html=True)

# ---------------- Input Section ----------------
st.markdown('<div class="futuristic-box">Upload a video or paste a YouTube URL below.</div>', unsafe_allow_html=True)
mode = st.radio("Choose input type:", ["Upload Video", "YouTube URL"])
video_path = None
tmpdir = tempfile.mkdtemp()

if mode == "Upload Video":
    uploaded = st.file_uploader("Upload a video file", type=["mp4","mkv","mov","avi"])
    if uploaded:
        video_path = os.path.join(tmpdir, uploaded.name)
        with open(video_path, "wb") as f:
            f.write(uploaded.getbuffer())
elif mode == "YouTube URL":
    url = st.text_input("Paste YouTube URL")
    if url:
        st.info("Downloading YouTube audio via yt-dlp...")
        try:
            video_path = os.path.join(tmpdir, "yt_audio.mp3")
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": video_path,
                "quiet": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            st.success("YouTube audio downloaded successfully!")
        except Exception as e:
            st.error(f"Error downloading YouTube video: {e}")

# ---------------- Language Selection ----------------
source_lang = st.selectbox("Source Language of Video:", list(HF_MODELS.keys()))
target_lang = st.selectbox("Translate to:", list(HF_MODELS.keys()))
run_btn = st.button("Start Translation")

# ---------------- Main Processing ----------------
if run_btn and video_path:
    st.info("🔎 Extracting audio...")
    audio_file = os.path.join(tmpdir, "audio.wav")
    clip = AudioFileClip(video_path)
    clip.write_audiofile(audio_file, logger=None)

    st.info("🎙️ Transcribing with HuggingFace Whisper...")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        chunk_length_s=30,
        generate_kwargs={"return_timestamps": False}
    )
    transcription = asr(audio_file)
    transcript_text = transcription["text"]
    st.success("✅ Transcription complete!")

    st.subheader("Transcript:")
    st.text_area("Transcript", transcript_text, height=300)

    # ---------------- Translation ----------------
    st.info("🔄 Translating text...")
    translated_text = transcript_text
    if target_lang != "English" and HF_MODELS.get(target_lang):
        try:
            translator = pipeline("translation", model=HF_MODELS[target_lang])
            translated_text = translator(transcript_text, max_length=4000)[0]['translation_text']
        except Exception as e:
            st.warning(f"Translation failed: {e}")
            translated_text = transcript_text

    st.subheader(f"Translated Text ({target_lang}):")
    st.text_area("Translation", translated_text, height=300)

    # ---------------- Audio Script ----------------
    st.info("🔊 Generating audio script...")
    audio_script_file = os.path.join(tmpdir, f"audio_script_{target_lang}.mp3")
    tts = gTTS(text=translated_text, lang=GTTS_LANG_MAP.get(target_lang, "en"))
    tts.save(audio_script_file)
    st.audio(audio_script_file, format="audio/mp3")
    st.download_button("📥 Download Audio Script", audio_script_file)

    # ---------------- Download Transcripts ----------------
    transcript_file = os.path.join(tmpdir, "transcript.txt")
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write(transcript_text)
    st.download_button("📥 Download Transcript", transcript_file)

    translation_file = os.path.join(tmpdir, f"translation_{target_lang}.txt")
    with open(translation_file, "w", encoding="utf-8") as f:
        f.write(translated_text)
    st.download_button("📥 Download Translation", translation_file)

    st.success("🎉 Done! Your translation and audio script are ready.")
