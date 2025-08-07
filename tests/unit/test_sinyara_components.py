# File: tests/unit/test_sinyara_components.py

import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from synca_app.sinyara import SignRecognizer, TextAssembler

# --- Pengujian untuk Kelas SignRecognizer ---

@patch('synca_app.sinyara.tf.image.resize') # Mock fungsi pra-pemrosesan
@patch('synca_app.sinyara.load_model') # Mock pemuatan model AI
def test_recognize_sign_from_frame(mock_load_model, mock_resize):
    """
    Tes unit untuk memastikan SignRecognizer memproses frame dan mengembalikan label dengan benar.
    """
    # 1. Setup Mock
    mock_model = MagicMock()
    # Atur model palsu untuk mengembalikan array probabilitas
    # yang menunjukkan keyakinan 90% pada indeks kelas 1 ('A').
    mock_model.predict.return_value = np.array([[0.1, 0.9]])
    mock_load_model.return_value = mock_model
    
    # Atur mock resize untuk mengembalikan nilai dummy agar tidak error
    mock_resize.return_value = np.zeros((64, 64, 3))

    # Inisialisasi kelas dengan model palsu
    class_labels = {0: 'H', 1: 'A'}
    recognizer = SignRecognizer(model_path="fake/path", class_labels=class_labels)

    # 2. Aksi
    # Buat frame video palsu menggunakan NumPy
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    recognized_sign = recognizer.recognize(fake_frame)

    # 3. Verifikasi
    mock_load_model.assert_called_once_with("fake/path")
    mock_model.predict.assert_called_once()
    assert recognized_sign == 'A', "Harusnya mengenali isyarat 'A' dari prediksi mock"


# --- Pengujian untuk Kelas TextAssembler ---

@pytest.fixture
def assembler():
    """Fixture untuk menyediakan instance TextAssembler baru di setiap tes."""
    return TextAssembler()

def test_text_assembler_add_signs(assembler):
    """Tes penambahan karakter normal."""
    assembler.add_sign('S')
    assembler.add_sign('A')
    assert assembler.get_current_text() == "SA"

def test_text_assembler_add_space(assembler):
    """Tes penambahan isyarat spasi."""
    assembler.add_sign('SAYA')
    assembler.add_sign('SPACE')
    assembler.add_sign('MAKAN')
    assert assembler.get_current_text() == "SAYA MAKAN"

def test_text_assembler_backspace(assembler):
    """Tes fungsi hapus (backspace)."""
    assembler.add_sign('HALO')
    assembler.backspace()
    assert assembler.get_current_text() == "HAL"

def test_text_assembler_clear(assembler):
    """Tes fungsi untuk menghapus semua teks."""
    assembler.add_sign('INI TEKS PANJANG')
    assembler.clear()
    assert assembler.get_current_text() == ""