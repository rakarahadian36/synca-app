import pytest
from unittest.mock import patch, MagicMock

# Asumsikan ada fungsi orkestrasi utama di sinyara.py
from synca_app.sinyara import process_video_stream

@patch('synca_app.sinyara.update_ui_display') # Mock fungsi yang menampilkan teks ke layar
@patch('synca_app.sinyara.SignRecognizer.recognize') # Mock output dari pengenal isyarat
def test_full_stream_processing_flow(mock_recognize, mock_update_ui):
    """
    Tes integrasi untuk alur dari stream video hingga teks ditampilkan di UI.
    """
    # 1. Konfigurasi Mock
    # Atur agar mock_recognize mengembalikan urutan isyarat tertentu
    # setiap kali ia dipanggil.
    mock_recognize.side_effect = ['H', 'A', 'L', 'O', 'SPACE', 'A', 'P', 'A']

    # Buat stream video palsu (daftar objek frame palsu)
    # Isinya tidak penting karena `recognize` sudah di-mock
    fake_video_stream = [b'frame1', b'frame2', b'frame3', b'frame4',
                         b'frame5', b'frame6', b'frame7', b'frame8']

    # 2. Aksi
    # Jalankan fungsi utama yang memproses stream
    process_video_stream(fake_video_stream)

    # 3. Verifikasi
    # Pastikan fungsi `recognize` dipanggil untuk setiap frame
    assert mock_recognize.call_count == len(fake_video_stream)

    # Pastikan UI di-update dengan teks yang benar pada panggilan terakhir
    # MagicMock menyimpan semua panggilan yang terjadi padanya
    final_call_args = mock_update_ui.call_args
    final_text = final_call_args.args[0]
    assert final_text == "HALO APA"