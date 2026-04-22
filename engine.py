import os
import json
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from groq import Groq

# 1. KONFIGURASI LINGKUNGAN
load_dotenv()
# Mengambil API Key dari Environment Variable (diatur di Dashboard Railway nanti)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

app = FastAPI()

# Memungkinkan dashboard atau frontend Anda nanti mengakses API ini
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

# Menentukan lokasi folder utama agar pembacaan file JSON tidak error di server
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Memory Storage untuk percakapan (State Management)
# Catatan: Di produksi, gunakan Redis atau Database jika user sudah banyak
chat_histories = {}

def get_config(category):
    """Membaca folder data klien secara dinamis berdasarkan kategori"""
    # Menggabungkan path secara aman (Contoh: data/entertainment/profile.json)
    path = os.path.join(BASE_DIR, "data", category)
    
    try:
        with open(os.path.join(path, "profile.json"), "r") as f: profile = json.load(f)
        with open(os.path.join(path, "items.json"), "r") as f: items = json.load(f)
        with open(os.path.join(path, "persona.json"), "r") as f: persona = json.load(f)
        return profile, items, persona
    except Exception as e:
        print(f"Error pembacaan file di folder {category}: {e}")
        return None, None, None

@app.get("/")
def root():
    """Endpoint untuk cek apakah server sudah live"""
    return {"status": "Aksara AI Engine is Running", "model": "Llama 3.3 70B"}

@app.post("/chat")
async def chat_endpoint(request: Request):
    global chat_histories
    try:
        raw_data = await request.json()
        user_msg = raw_data.get("message", "")
        # Gunakan category dari request, default ke 'entertainment'
        category = raw_data.get("category", "entertainment")
        
        # 2. LOAD DATA KLIEN
        profile, items, persona = get_config(category)
        
        if not persona:
            return {"reply": "Mohon maaf, konfigurasi untuk layanan ini belum tersedia di server kami."}

        # 3. SETUP SYSTEM INSTRUCTION (JIWA & SOP BOT)
        sys_instr = f"""
        PERAN: {persona.get('vibe', 'Asisten Virtual')} di {profile.get('store_name', 'Bisnis Kami')}.
        INFO BISNIS: {profile.get('identity', '')}. Lokasi: {profile.get('location', 'Indonesia')}.
        DATA PRODUK/AREA: {json.dumps(items)}.
        ATURAN: {'. '.join(persona.get('rules', []))}.
        ALUR: {', '.join(persona.get('steps', []))}.
        """

        # Inisialisasi history jika sesi untuk kategori ini baru dimulai
        if category not in chat_histories:
            chat_histories[category] = [{"role": "system", "content": sys_instr}]

        # Tambahkan pesan user ke riwayat
        chat_histories[category].append({"role": "user", "content": user_msg})

        # 4. EKSEKUSI API GROQ
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=chat_histories[category],
            temperature=0.7,
            max_tokens=1024,
        )
        
        reply_text = completion.choices[0].message.content
        
        # Simpan respon model ke history agar AI ingat konteks pembicaraan sebelumnya
        chat_histories[category].append({"role": "assistant", "content": reply_text})

        # Batasi riwayat (Keep last 15 messages) agar performa tetap cepat dan hemat token
        if len(chat_histories[category]) > 15:
            system_msg = chat_histories[category][0]
            chat_histories[category] = [system_msg] + chat_histories[category][-14:]

        # Bersihkan output dari simbol bintang (*) agar tampilan di chat bersih
        clean_reply = reply_text.replace("*", "").strip()
        
        return {"reply": clean_reply}

    except Exception as e:
        print(f"LOG ERROR: {e}")
        return {"reply": "Mohon maaf, saya sedang mengalami kendala teknis sejenak. Bisa bantu ulangi pesan Anda? 🙏"}

if __name__ == "__main__":
    import uvicorn
    # Jalankan server. Port diambil dari environment variable PORT (untuk Railway) atau 8000 (untuk lokal)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
