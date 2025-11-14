# ------------------------------------------------------------
# 🗣️ TEXT TO SPEECH CONVERSION PROGRAM
# ------------------------------------------------------------
# This program converts any text input into speech using the
# Google Text-to-Speech (gTTS) library and plays the generated
# audio file using playsound.
#
# Features:
# ✅ Converts text to natural-sounding speech
# ✅ Supports multiple languages
# ✅ Automatically saves the audio file (MP3)
# ✅ Plays the file immediately after creation
# ------------------------------------------------------------

# Importing required libraries
from gtts import gTTS        # Google Text-to-Speech library
import os                    # To handle file operations (optional)
import platform
import subprocess

# Try to use playsound if available; otherwise fall back to a platform player (macOS: afplay)
try:
    from playsound import playsound   # To play the generated audio
    _playsound_available = True
except Exception:
    _playsound_available = False

def _play_file(filename: str) -> None:
    """Play an audio file using playsound if available, otherwise use a platform fallback.

    On macOS this uses the builtin `afplay`. On other systems it will attempt `mpg123`.
    If no player is available the function prints a helpful message.
    """
    if _playsound_available:
        playsound(filename)
        return

    system = platform.system()
    if system == "Darwin":
        # macOS builtin player
        try:
            subprocess.run(["afplay", filename], check=True)
            return
        except Exception:
            pass

    # Try a common CLI player (mpg123)
    try:
        subprocess.run(["mpg123", filename], check=True)
        return
    except Exception:
        pass

    print("⚠️ No audio player available to play the file. Install 'playsound' or 'mpg123', or run on macOS where 'afplay' is available.")

# ------------------------------------------------------------
# FUNCTION: text_to_speech
# ------------------------------------------------------------
# Parameters:
#   text     → The text you want to convert to speech
#   filename → The name of the audio file to be saved (default: 'output.mp3')
#   lang     → The language code (default: 'en' for English)
#
# Description:
#   - Converts the given text to speech using gTTS
#   - Saves it as an MP3 file
#   - Plays the audio immediately
# ------------------------------------------------------------
def text_to_speech(text, filename="output.mp3", lang="en"):
    try:
        # Create a gTTS object
        # slow=False → speaks normally, not slowly
        speech = gTTS(text=text, lang=lang, slow=False)

        # Save the generated speech to an MP3 file
        speech.save(filename)
        print(f"\n✅ Audio file '{filename}' has been created successfully!")

        # Play the generated speech
        print("▶️ Playing your audio now...")
        _play_file(filename)

        print("\n✅ Done! Your text has been successfully converted to speech.\n")

    except Exception as e:
        print("⚠️ An error occurred during the conversion process:")
        print(e)

# ------------------------------------------------------------
# MAIN PROGRAM
# ------------------------------------------------------------
if __name__ == "__main__":
    print("------------------------------------------------------------")
    print("🎤 WELCOME TO THE TEXT TO SPEECH CONVERTER 🎶")
    print("------------------------------------------------------------")
    print("Instructions:")
    print("👉 Type or paste any text below and press Enter.")
    print("👉 You can modify the language code to hear other voices.")
    print("   Examples: 'en' = English, 'hi' = Hindi, 'ta' = Tamil, 'fr' = French")
    print("------------------------------------------------------------\n")

    # Take input text from the user
    text = input("🗣️ Enter the text you want to convert to speech:\n> ")

    # Validate if text is empty or only spaces
    if not text.strip():
        print("\n⚠️ You didn’t enter any text. Please run the program again and enter something meaningful.")
    else:
        # Ask user if they want to change language
        choice = input("\n🌐 Do you want to change the language? (default: English) [y/n]: ").strip().lower()

        if choice == "y":
            lang = input("Enter the language code (e.g., 'en', 'hi', 'ta', 'fr'): ").strip().lower()
        else:
            lang = "en"  # default English

        # Ask user if they want a custom filename
        fname = input("\n💾 Enter the output file name (without extension, default: output): ").strip()
        if fname == "":
            fname = "output"

        # Final filename with .mp3 extension
        filename = f"{fname}.mp3"

        # Call the text_to_speech() function
        text_to_speech(text, filename, lang)

        print("🎉 Thank you for using the Text-to-Speech Converter!")