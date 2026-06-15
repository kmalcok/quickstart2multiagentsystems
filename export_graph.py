"""
export_graph.py
===============
Graph'ın görselini PNG olarak dışa aktarır (LangGraph'in Mermaid PNG exporter'ı).
Çıktı: proje kökünde "graph.png".

Çalıştırmak için:
    python export_graph.py
"""

import sys

sys.path.insert(0, "src")

from graph import build_graph

graph = build_graph()

# get_graph() çizilebilir bir temsil döndürür; draw_mermaid_png() bunu PNG'ye çevirir.
png_bytes = graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(png_bytes)

print("OK: graph.png olusturuldu.")
