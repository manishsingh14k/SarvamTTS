import base64
import os
import io
from pydub import AudioSegment
from sarvamai import SarvamAI
from dotenv import load_dotenv


class SarvamTTSProcessor:
    def __init__(self, name='', chunk_limit=2400, speaker = "roopa", pace = 0.95, temperature = 0.7, lang = "hi-IN", sample_rate = 48000, codec = "wav"):
        """
        Initializes the Sarvam TTS Processor.
        """
        load_dotenv()
        self.name = name
        self.api_key = os.getenv("SARVAM_API_KEY")
        if not self.api_key:
            raise ValueError("API Key is required. Set it in .env or pass it to the constructor.")
        
        self.client = SarvamAI(api_subscription_key=self.api_key)
        self.chunk_limit = chunk_limit
        self.model = "bulbul:v3"
        self.lang = lang
        self.speaker = speaker
        self.pace = pace
        self.sample_rate = sample_rate
        self.output_audio_codec = codec
        self.temperature = temperature

        # 0 Initialize an empty AudioSegment instead of a byte string
        self.combined_speech = AudioSegment.empty()

    def _get_clean_chunk(self, text, current_index):
        """
        Calculates the best end index for a chunk to avoid cutting words.
        """
        end_index = current_index + self.chunk_limit

        # 2. If we aren't at the end of the text, find the last space
        if end_index < len(text):
            # Look backwards from the limit to find the nearest space
            end_index = text.rfind(" ", current_index, end_index)

            # Safety check: if no space is found (one very long word), 
            # revert to hard cut to avoid infinite loop
            if end_index <= current_index:
                end_index = current_index + self.chunk_limit
        
        return end_index

    def process_text(self, text):
        """
        Chunks the text, calls the API, and combines the audio.
        """
        print(f"Starting TTS processing for {len(text)} characters...")
        
        self.combined_speech = AudioSegment.empty() # Reset for new processing
        current_index = 0
        total_processed = 0
        chunk_count = 0

        while current_index < len(text):
            end_index = self._get_clean_chunk(text, current_index)
            text_chunk = text[current_index:end_index]
            
            if text_chunk:
                chunk_count += 1
                print(f"Processing chunk: Index {current_index} to {end_index} ({len(text_chunk)} chars)")
                
                try:
                    # API Call
                    audio_response = self.client.text_to_speech.convert(
                        text=text_chunk,
                        model=self.model,
                        target_language_code=self.lang,
                        speaker=self.speaker,
                        pace=self.pace,
                        speech_sample_rate=self.sample_rate,
                        output_audio_codec=self.output_audio_codec,
                        temperature=self.temperature
                    )
                    
                    # Convert response to audio segment
                    audio_data_str = "".join(audio_response.audios)
                    chunk_bytes = base64.b64decode(audio_data_str)
                    
                    segment = AudioSegment.from_file(io.BytesIO(chunk_bytes), format="wav")
                    
                    # Append audio (add 200ms silence between chunks for natural flow)
                    self.combined_speech += segment
                    # self.combined_speech += AudioSegment.silent(duration=200) 

                    total_processed += len(text_chunk)
                    
                except Exception as e:
                    print(f"Error processing chunk {chunk_count}: {e}")
                    break

            # Important: Move index to the original end_index to avoid infinite loops
            # if we stripped trailing spaces
            current_index = end_index

        print(f"Processed {total_processed}/{len(text)} characters.")
        return self.combined_speech

    def save(self, filename="output.wav"):
        """
        Exports the accumulated audio to a file.
        """
        filename = f"{self.name}_t{self.temperature}_p{self.pace}_Bulbul_v3_sc.wav"
        if len(self.combined_speech) > 0:
            self.combined_speech.export(filename, format="wav")
            print(f"File saved successfully: {filename}")
        else:
            print("No audio data to save.")

# --- Example Usage ---
if __name__ == "__main__":
    my_text = "आपका बहुत लंबा टेक्स्ट यहाँ आएगा..." # Your long text here
    
    processor = SarvamTTSProcessor()
    
    # Generate the audio
    processor.process_text(my_text)
    
    # Save to disk
    processor.save("final_combined_output.wav")