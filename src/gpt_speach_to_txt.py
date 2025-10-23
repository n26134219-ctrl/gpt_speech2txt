
# import speech_recognition as sr
import pyaudio
# import os
from faster_whisper import WhisperModel
# import threading 
import webrtcvad
# import time
import collections
import wave  # 讀寫音訊檔案格式的模組

# 初始化 webrtcvad，設置靈敏度等級，範圍0~3，數值越大靈敏度越高
vad = webrtcvad.Vad(1)  # 從 2 改為 1（降低靈敏度，減少誤判）

# 音頻格式設定：16位整數、單聲道、16kHz 採樣率（webrtcvad要求）
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

# 設定每個音訊片段長度為30毫秒，方便即時判斷是否有語音
CHUNK_DURATION = 0.03
CHUNK_SIZE = int(RATE * CHUNK_DURATION)  # 計算每片段的音訊樣本數


# 定義判斷函式，使用VAD判斷音訊片段是否包含語音
def is_speech(frame):
    # 將取得的frame送入webrtcvad判斷，傳回True則含語音
    return vad.is_speech(frame, RATE)

# 將音訊片段寫入 .wav 檔
def write_wave(path, frames):
    wf = wave.open(path, 'wb')     # 開啟要寫入的檔案
    wf.setnchannels(CHANNELS)      # 設定聲道數 (單聲道)
    wf.setsampwidth(2)             # 16位元(2byte)音訊樣本寬度
    wf.setframerate(RATE)          # 設定取樣率
    wf.writeframes(b''.join(frames))  # 寫入所有音訊片段（連接成大聲音流）
    wf.close()                    # 關閉檔案
    return path

def transcribe_with_faster_whisper(wav_path, model_size="medium"):
    # device="cuda" 代表用 GPU，如果沒有 GPU 可以改為 "cpu"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(wav_path, language="zh", temperature=0.1, vad_filter=True    )
    print(f"偵測語言：{info.language}，信心度：{info.language_probability}")
    result = ""
    for segment in segments:
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
        result += segment.text
    return result



def save_transcription(result, filename="transcription_log.txt"):
    """
    將辨識結果附加到文字檔
    """
    with open(filename, "a", encoding="utf-8") as f:
        f.write(f"{result}\n")
    
    print(f"已保存到 {filename}")

# 初始化PyAudio，負責管控音訊硬體流
audio = pyaudio.PyAudio()
print("開始低耗能監聽...")
# 開啟麥克風串流
stream = audio.open(format=FORMAT,       # 音訊格式
                    channels=CHANNELS,   # 聲道數
                    rate=RATE,           # 採樣率
                    input=True,          # 代表輸入設備為麥克風
                    frames_per_buffer=CHUNK_SIZE)  # 一次讀取多少音訊數據

# 持續監聽錄音
# 持續監聽錄音
def listen_and_record():
    print("開始監聽麥克風")
    audio_buffer = []
    voiced_frames = collections.deque(maxlen=int(1.0/CHUNK_DURATION))  # 1秒緩衝 # 但增加錄音緩衝時間，減少截斷
     
    triggered = False  # 是否已啟動錄音
    silence_threshold = 1.5  #  改為 1.5 秒
    silence_duration = 0  # 計算連續靜音的時間
    
    try:
        while True:
            frame = stream.read(CHUNK_SIZE, exception_on_overflow=False)

            if not triggered:
                # 尚未開始錄音前
                voiced_frames.append(frame)
                if sum(is_speech(f) for f in voiced_frames) > 0.9 * voiced_frames.maxlen:
                    triggered = True
                    audio_buffer.extend(voiced_frames)
                    voiced_frames.clear()
                    print("偵測到語音，開始錄音")
            else:
                # 錄音中
                audio_buffer.append(frame)

                if not is_speech(frame):
                    # 累計靜音時間
                    silence_duration += CHUNK_DURATION
                    
                    if silence_duration > silence_threshold:
                        # 連續靜音超過閾值，停止錄音
                        print(f"偵測到 {silence_threshold} 秒靜音，錄音結束")
                        wavfile_path = write_wave("output.wav", audio_buffer)
                        print("錄音儲存完成")
                        
                        result = transcribe_with_faster_whisper(wavfile_path)
                        print("辨識結果：", result)
                        
                        # 重置狀態
                        audio_buffer = []
                        silence_duration = 0
                        triggered = False
                else:
                    # 檢測到語音，重置靜音計數
                    silence_duration = 0
                    
    except KeyboardInterrupt:
        print("\n監聽結束")
        pass


listen_and_record()