"""Create a tiny synthetic Thai text file for smoke-testing the training pipeline."""

from pathlib import Path

lines = []
base = [
    "วันนี้อากาศดีมาก เราไปเดินเล่นที่สวนสาธารณะ",
    "แมวตัวนั้นนั่งอยู่บนโต๊ะและมองออกไปนอกหน้าต่าง",
    "เด็กนักเรียนอ่านหนังสือก่อนสอบที่ห้องสมุด",
    "แม่ทำอาหารเช้าและเตรียมกาแฟให้ทุกคน",
    "ฝนตกเบาๆ ทำให้ถนนเปียกและอากาศเย็นลง",
    "ฉันชอบเรียนภาษาไทยเพราะคำศัพท์สวยงาม",
    "เขาไปตลาดเพื่อซื้อผักผลไม้และข้าวสาร",
    "รถไฟมาถึงสถานีตรงเวลาในเช้าวันจันทร์",
    "ครูอธิบายบทเรียนอย่างช้าๆ เพื่อให้นักเรียนเข้าใจ",
    "ในวันหยุดเราชอบทำอาหารและฟังเพลงที่บ้าน",
]
for i in range(400):
    lines.append(base[i % len(base)] + f" ครั้งที่ {i}\n")
out = Path("data/smoke_thai.txt")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(lines), encoding="utf-8")
print(out, len(lines))
