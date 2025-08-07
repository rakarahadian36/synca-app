import numpy as np
import tensorflow as tf
from typing import List, Dict, Any

# --- Komponen Logika Inti ---

def load_model(path: str) -> tf.keras.Model:
    """
    Memuat model AI dari file.
    Dalam aplikasi nyata, ini akan memuat file .h5 atau format lainnya.
    Untuk sekarang, kita akan asumsikan ini bekerja.
    """
    print(f"[*] Memuat model dari: {path}")
    # return tf.keras.models.load_model(path) # Baris kode asli
    return object() # Mengembalikan objek dummy untuk menghindari error jika file model tidak ada

def update_ui_display(text: str):
    """
    Fungsi placeholder untuk memperbarui antarmuka pengguna (GUI).
    Dalam aplikasi nyata, ini akan mengubah teks pada label di layar.
    """
    print(f"UI Tampilan: {text}")


class SignRecognizer:
    """
    Kelas untuk mengenali isyarat dari sebuah frame video.
    """
    def __init__(self, model_path: str, class_labels: Dict[int, str]):
        self.model = load_model(model_path)
        self.labels = class_labels

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Melakukan pra-pemrosesan frame sebelum dimasukkan ke model.
        Contoh: mengubah ukuran, normalisasi.
        """
        # Ubah ukuran ke input yang diharapkan model (misal: 64x64)
        resized_frame = tf.image.resize(frame, (64, 64))
        # Normalisasi piksel ke rentang [0, 1] dan tambahkan dimensi batch
        processed_frame = np.expand_dims(resized_frame / 255.0, axis=0)
        return processed_frame

    def recognize(self, frame: np.ndarray) -> str:
        """
        Mengenali sebuah isyarat dari frame yang diberikan.
        """
        if self.model is None:
             return '' # Menghindari error jika model gagal dimuat

        processed_frame = self._preprocess_frame(frame)
        
        # --- BAGIAN YANG DIPERBAIKI ---
        # Lakukan prediksi menggunakan model (yang di-mock dalam tes)
        predictions = self.model.predict(processed_frame)
        
        # Ambil indeks kelas dengan probabilitas tertinggi dari hasil prediksi
        predicted_class_index = np.argmax(predictions[0])
        # -----------------------------
        
        return self.labels.get(predicted_class_index, "")


class TextAssembler:
    """
    Kelas untuk merakit teks dari urutan isyarat yang dikenali.
    """
    def __init__(self):
        self._current_text = ""

    def add_sign(self, sign: str):
        """Menambahkan isyarat ke teks. 'SPACE' akan menjadi spasi."""
        if sign == 'SPACE':
            self._current_text += ' '
        elif sign:
            self._current_text += sign

    def backspace(self):
        """Menghapus karakter terakhir."""
        self._current_text = self._current_text[:-1]

    def clear(self):
        """Menghapus semua teks."""
        self._current_text = ""

    def get_current_text(self) -> str:
        """Mengembalikan teks saat ini."""
        return self._current_text

# --- Fungsi Orkestrasi ---

def process_video_stream(video_frames: List[Any]):
    """
    Fungsi utama yang mengorkestrasi seluruh alur kerja Sinyara.
    """
    # Inisialisasi komponen
    labels = {0: 'H', 1: 'A', 2: 'L', 3: 'O', 4: 'SPACE'}
    recognizer = SignRecognizer(model_path="models/sinyara_v1.h5", class_labels=labels)
    assembler = TextAssembler()

    print("\n--- Memulai Proses Stream Sinyara ---")
    for frame in video_frames:
        # 1. Kenali isyarat dari frame
        recognized_sign = recognizer.recognize(frame)
        
        # 2. Tambahkan isyarat ke perakit teks
        assembler.add_sign(recognized_sign)
        
        # 3. Perbarui tampilan UI dengan teks terbaru
        current_text = assembler.get_current_text()
        update_ui_display(current_text)
    print("--- Proses Stream Selesai ---\n")