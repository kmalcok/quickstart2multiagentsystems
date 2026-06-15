# Introduction to Multi-Agent Systems with LangGraph

### LangGraph ile çoklu agent sistemlere giriş — sıfırdan, çalışan bir örnekle

Son dönemde LLM uygulamaları "tek bir prompt, tek bir cevap" olmaktan çıktı.
Artık **plan yapan**, **araç (tool) kullanan**, **karar veren** ve gerektiğinde
**birbirine iş devreden** sistemler kuruyoruz. Bu yazıda, bu tür sistemleri
inşa etmek için tasarlanmış **LangGraph** kütüphanesini kullanarak, küçük ama
gerçek bir **multi-agent** sistem kuracağız.

Sonunda elimizde şu olacak: kullanıcının sorusunu okuyup işi doğru uzmana
yönlendiren bir **supervisor (yönetici) agent**, bir **researcher (araştırmacı)
agent** ve bir **math (matematikçi) agent**.

Hadi başlayalım.

---

## 1. Multi-agent sistem nedir, neden gerekir?

Bir **agent**, kısaca; bir hedefe ulaşmak için kendi kararlarıyla adım atan,
gerektiğinde araç kullanan bir LLM döngüsüdür. Tek bir agent'a her şeyi
yaptırmaya çalışmak (araştır, hesapla, yaz, özetle, kontrol et...) genelde şu
sorunları doğurur:

- **Prompt şişmesi:** Tek agent'ın system prompt'u devasa ve karmaşık olur.
- **Odak kaybı:** Model bir işe odaklanmak yerine her şeyi yarım yapar.
- **Bakımsızlık:** Yeni bir yetenek eklemek tüm sistemi riske atar.

**Multi-agent** yaklaşımı bu işi böler: her agent **tek bir işte uzmanlaşır**,
ve bir **koordinasyon mekanizması** onları yönetir. Tıpkı bir takımda yönetici
+ uzmanlar gibi. Bu yazıda kuracağımız desen tam olarak budur: **supervisor
pattern**.

---

## 2. Neden LangChain değil de LangGraph?

Klasik bir **chain** (zincir) düz bir hattır: A → B → C. Girdi girer, çıktı
çıkar. Ama gerçek agent'lar **döngüseldir**:

> düşün → araç çağır → sonucu gör → tekrar düşün → ... → bitir

Bu "tekrar tekrar" kısmı düz zincirlerle ifade etmesi zordur. **LangGraph**
tam da burada devreye girer. Uygulamanı bir **graph** (çizge) olarak
modellersin:

- **Node (düğüm):** İş yapan bir fonksiyon ya da agent.
- **Edge (kenar):** Bir düğümden diğerine geçiş.
- **Conditional edge (koşullu kenar):** Bir fonksiyonun çıktısına göre
  "şuraya git" diyen dallanma.
- **State (durum):** Tüm graph boyunca taşınan ortak hafıza.

Bu yapı sayesinde döngüler, dallanmalar ve "geri dönüşler" doğal biçimde
ifade edilir. Bizim supervisor'ımızın uzmanlara iş dağıtıp sonra tekrar kontrolü
ele alması, işte bu graph mantığıyla mümkün olur.

---

## 3. Ne inşa edeceğiz?

Mimarimiz şöyle çalışacak:

1. Kullanıcı bir soru sorar.
2. **Supervisor** soruyu okur ve "bu işi hangi uzman yapsın?" diye karar verir.
3. İlgili **uzman agent** çalışır (gerekirse aracını kullanır).
4. Sonuç tekrar **supervisor'a** döner.
5. Supervisor iş bittiyse `FINISH` der; bitmediyse başka bir uzmana yönlendirir.

Akış şeması:

```
        START
          |
          v
     +------------+   "researcher"
     | SUPERVISOR | ----------------> [ RESEARCHER ] --+
     |            | ----------------> [   MATH     ] --+
     +------------+   "math"                           |
          ^   |                                        |
          |   | "FINISH"                               |
          |   v                                        |
          |  END                                       |
          +--------------------------------------------+
            (her uzman işi bitince supervisor'a döner)
```

Proje dosya yapımız da sade olacak:

```
multi-agent-langgraph/
├── requirements.txt
├── .env
└── src/
    ├── tools.py    # agent'ların kullandığı araçlar
    ├── graph.py    # state, agent'lar, supervisor, graph kurulumu
    └── main.py     # çalıştırma
```

---

## 4. Kurulum

### 4.1. Sanal ortam (virtual environment)

Bağımlılıkları sistemden izole etmek için bir **virtual environment** kuralım.
Proje klasöründe:

```bash
# Sanal ortamı oluştur
python -m venv venv

# Aktifleştir (Windows / PowerShell)
.\venv\Scripts\Activate.ps1

# Aktifleştir (macOS / Linux)
source venv/bin/activate
```

### 4.2. Bağımlılıklar

Bir `requirements.txt` oluştur:

```
langgraph
langchain
langchain-openai
python-dotenv
```

Kurulumu yap:

```bash
pip install -r requirements.txt
```

> Burada bir **OpenAI** modeli (`gpt-4o-mini`) kullanacağız çünkü ucuz, hızlı ve
> öğrenmek için fazlasıyla yeterli. İstersen başka bir provider'a da kolayca
> geçebilirsin.

### 4.3. API anahtarı

Anahtarını koda gömme. Bir `.env` dosyası oluştur:

```
OPENAI_API_KEY=buraya_kendi_anahtarini_yaz
OPENAI_MODEL=gpt-4o-mini
```

`.env` dosyasını **`.gitignore`'a ekle** ki yanlışlıkla repo'ya gitmesin.

---

## 5. Adım adım kod

### 5.1. `tools.py` — Araçlar (tools)

Bir **tool**, LLM'in çağırabileceği normal bir Python fonksiyonudur. `@tool`
dekoratörüyle işaretlediğimizde LangChain; fonksiyonun adını, ne işe
yaradığını (docstring'den) ve parametrelerini (tip ipuçlarından) otomatik
çıkarır. Böylece model "şu fonksiyonu şu argümanla çağır" diyebilir.

İki aracımız olacak: bir **calculator** ve bir **web search**.

```python
from langchain_core.tools import tool


@tool
def calculate(expression: str) -> str:
    """Matematiksel bir ifadeyi hesaplar (ör. "2 + 2", "15 * 7")."""
    # Güvenlik notu: eval() her türlü Python kodunu çalıştırabildiği için
    # tehlikelidir. Öğrenme amaçlı, sadece izin verilen karakterlere bakarak
    # basit bir koruma ekliyoruz. Gerçek projede "numexpr" gibi güvenli bir
    # kütüphane veya bir math parser kullanın.
    allowed_chars = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed_chars):
        return "Error: expression contains invalid characters."

    try:
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"
```

Web search için gerçek bir projede **Tavily**, **SerpAPI** ya da
**DuckDuckGo** gibi bir servis çağrılır (bunlar ayrı API anahtarı ister).
Yazıyı anahtar bağımlılığından kurtarmak için burada küçük, **sahte** bir
bilgi tabanı kullanıyoruz; mantık birebir aynı kalır:

```python
_FAKE_KNOWLEDGE_BASE = {
    "langgraph": (
        "LangGraph is a library by the LangChain team for building stateful, "
        "multi-agent applications. You model your app as a graph of nodes and edges."
    ),
    "python": (
        "Python is a highly readable, general-purpose programming language, "
        "widely used in AI and data science."
    ),
    "openai": (
        "OpenAI is an AI company that develops the GPT family of language "
        "models, such as gpt-4o and gpt-4o-mini."
    ),
}


@tool
def web_search(query: str) -> str:
    """Verilen konu hakkında arama yapıp özet bilgi döndürür."""
    query_lower = query.lower()
    for key, info in _FAKE_KNOWLEDGE_BASE.items():
        if key in query_lower:
            return f"Search result ({key}): {info}"

    return (
        f"No record found for '{query}'. "
        "Answer with your best guess using your own general knowledge."
    )


# Her uzmana kendi tool setini veriyoruz.
math_tools = [calculate]
research_tools = [web_search]
```

> Dikkat: tool'un **docstring'i** modelin o aracı ne zaman kullanacağını anladığı
> yerdir. Bu yüzden docstring'leri net yazmak, prompt yazmak kadar önemlidir.

---

### 5.2. `graph.py` — Sistemin kalbi

Burada dört şeyi tanımlayacağız: **model**, **state**, **agent'lar** ve
**graph**.

#### Model

Tüm agent'lar aynı modeli paylaşacak. `temperature=0` daha tutarlı, daha az
"yaratıcı" cevaplar verir; matematik ve yönlendirme kararları için bunu isteriz.

```python
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from tools import math_tools, research_tools

load_dotenv()  # .env dosyasındaki anahtarları ortama yükler

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
```

#### State (durum)

**State**, graph boyunca tüm düğümler arasında gezen ortak hafızadır. Her düğüm
state'i okur ve bir kısmını günceller.

```python
class AgentState(TypedDict):
    # messages: konuşma geçmişi. "add_messages" bir REDUCER'dır; yeni mesajları
    # üzerine yazmaz, listeye EKLER. Böylece tüm geçmiş birikerek saklanır.
    messages: Annotated[list, add_messages]

    # next: supervisor'ın bir sonraki adım kararı ("researcher", "math", "FINISH").
    next: str
```

Buradaki en önemli kavram **reducer**. Normalde state'i güncellerken yeni değer
eskisinin yerine geçer. Ama `messages` alanına `add_messages` reducer'ını
bağladığımız için, dönen mesajlar listeye **eklenir**. Bu, konuşma geçmişini
kaybetmeden biriktirmenin LangGraph'taki yoludur.

#### Uzman agent'lar (worker agents)

`create_react_agent`, LangGraph'in hazır bir fonksiyonudur. Bir LLM + tool
listesi alır ve **ReAct** mantığında çalışan bir agent döndürür. ReAct =
model düşünür (**Reason**), gerekirse araç çağırır (**Act**), sonucu görür ve
cevabını üretir.

```python
researcher_agent = create_react_agent(
    llm,
    tools=research_tools,
    prompt=(
        "You are a researcher agent. Your job is to gather information on the "
        "given topic. Use the 'web_search' tool when you need information. "
        "Answer in Turkish, short and clear."
    ),
)

math_agent = create_react_agent(
    llm,
    tools=math_tools,
    prompt=(
        "You are a math agent. Whenever a calculation is needed, use the "
        "'calculate' tool instead of computing in your head. "
        "Answer in Turkish and state the result clearly."
    ),
)
```

#### Uzman düğümleri (worker nodes)

Her **node**, state'i girdi alan ve state'in güncellenecek kısmını (bir sözlük
olarak) döndüren bir fonksiyondur. Uzman agent'ı çalıştırıp ürettiği son mesajı,
kimin konuştuğunu belli etmek için bir `name` ile etiketleyip state'e ekliyoruz.

```python
def researcher_node(state: AgentState) -> dict:
    """Researcher agent'ını çalıştırıp cevabını konuşmaya ekler."""
    result = researcher_agent.invoke(state)
    last_message = result["messages"][-1].content
    return {"messages": [AIMessage(content=last_message, name="researcher")]}


def math_node(state: AgentState) -> dict:
    """Math agent'ını çalıştırıp cevabını konuşmaya ekler."""
    result = math_agent.invoke(state)
    last_message = result["messages"][-1].content
    return {"messages": [AIMessage(content=last_message, name="math")]}
```

#### Supervisor (yönetici) düğümü

Supervisor, bir sonraki adımda hangi uzmanın çalışacağına karar verir. Kararı
**serbest metin** olarak almak risklidir (model "araştırmacıya gönderelim
sanırım" gibi bir şey yazabilir). Bunun yerine modeli **structured output**
vermeye zorluyoruz: çıktı her zaman geçerli bir seçenek olur.

```python
MEMBERS = ["researcher", "math"]
OPTIONS = MEMBERS + ["FINISH"]


class Router(TypedDict):
    """Supervisor çıktısı: 'next' yalnızca izin verilen değerlerden biri olabilir."""
    next: Literal["researcher", "math", "FINISH"]


SUPERVISOR_PROMPT = (
    "You are a team manager. You manage the following specialists: "
    f"{MEMBERS}.\n"
    "Look at the user's request and decide which specialist should act NEXT.\n"
    "- For information, definitions or research: 'researcher'\n"
    "- For calculations or numeric work: 'math'\n"
    "After a specialist has answered, choose 'FINISH' if the user's request is "
    "fully satisfied. If a step is still missing, pick the relevant specialist "
    "again. Do not call the same specialist again unnecessarily."
)


def supervisor_node(state: AgentState) -> dict:
    """Konuşmayı değerlendirip sıradaki düğümü seçer."""
    messages = [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]
    # with_structured_output: modelin cevabını {"next": "..."} formatına zorlar.
    decision = llm.with_structured_output(Router).invoke(messages)
    return {"next": decision["next"]}
```

`Literal[...]` ve `with_structured_output` ikilisi burada işin sigortasıdır:
model ne yazarsa yazsın, `next` alanı yalnızca `researcher`, `math` veya
`FINISH` olabilir.

#### Yönlendirme fonksiyonu (conditional edge)

Supervisor'dan sonra graph'in nereye gideceğini bu fonksiyon belirler.
`state["next"]` değerini okur; `FINISH` ise akışı bitirir (`END`), değilse
ilgili uzmana yönlendirir.

```python
def next_step(state: AgentState) -> str:
    """state['next'] değerine göre akışı bitirir ya da uzmana yönlendirir."""
    if state["next"] == "FINISH":
        return END
    return state["next"]
```

#### Graph'i kurma

Şimdi düğümleri ve kenarları birleştiriyoruz. Akış her zaman supervisor'la
başlar; supervisor'dan sonra **conditional edge** devreye girer; her uzman
işini bitirince kararı **tekrar supervisor'a** bırakır.

```python
def build_graph():
    """Tüm düğüm ve kenarları birleştirip çalıştırılabilir bir graph döndürür."""
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("math", math_node)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        next_step,
        {
            "researcher": "researcher",
            "math": "math",
            END: END,
        },
    )

    builder.add_edge("researcher", "supervisor")
    builder.add_edge("math", "supervisor")

    return builder.compile()
```

Bu döngüsel yapı (uzman → supervisor → uzman → ... → END) tam da düz bir
chain ile kuramayacağımız şeydir ve LangGraph'in gücünü gösterir.

---

### 5.3. `main.py` — Çalıştırma

Son olarak graph'ı kurup soru soralım. `graph.stream(...)` graph'ı çalıştırır
ve **her düğüm tamamlandıkça** o düğümün çıktısını bize verir; böylece
supervisor'ın kararlarını ve uzmanların cevaplarını adım adım görebiliriz.

```python
import sys

from langchain_core.messages import HumanMessage

from graph import build_graph

# Windows konsolunda Türkçe karakterlerin düzgün basılması için UTF-8.
sys.stdout.reconfigure(encoding="utf-8")


def run_question(graph, question: str) -> None:
    """Tek bir soruyu graph üzerinden çalıştırıp akışı adım adım gösterir."""
    print(f"\n=== QUESTION: {question} ===")
    initial_state = {"messages": [HumanMessage(content=question)]}

    # stream_mode="updates": her adımda yalnızca DEĞİŞEN kısmı döndürür.
    for step in graph.stream(initial_state, stream_mode="updates"):
        for node_name, update in step.items():
            if node_name == "supervisor":
                print(f"\n[SUPERVISOR] -> decision: '{update.get('next')}'")
            else:
                messages = update.get("messages", [])
                if messages:
                    print(f"\n[{node_name.upper()}] answer:")
                    print(messages[-1].content)


if __name__ == "__main__":
    graph = build_graph()
    run_question(graph, "LangGraph nedir? Kısaca anlat.")
    run_question(graph, "127 ile 39'u çarpıp 100 ekle.")
```

Çalıştır:

```bash
python src/main.py
```

---

## 6. Örnek çıktı

İki farklı soru, iki farklı uzmana gidiyor — kararı supervisor veriyor:

```
=== QUESTION: LangGraph nedir? Kısaca anlat. ===

[SUPERVISOR] -> decision: 'researcher'

[RESEARCHER] answer:
LangGraph, LangChain ekosisteminde yer alan, yapay zekâ agent'larını ve
çok adımlı iş akışlarını graf yapısı ile kurmayı sağlayan bir framework'tür.
- Nodes: her adımda çalışan fonksiyonlar/agent'lar
- Edges: hangi adımdan hangi adıma geçileceği
- State: iş akışı boyunca taşınan ortak veri
...

[SUPERVISOR] -> decision: 'FINISH'

=== QUESTION: 127 ile 39'u çarpıp 100 ekle. ===

[SUPERVISOR] -> decision: 'math'

[MATH] answer:
Sonuç: 5053

[SUPERVISOR] -> decision: 'FINISH'
```

İlk soruda supervisor `researcher`'ı seçti, ikincisinde `math`'i. Math agent
işlemi `calculate` aracıyla yaptı (127 × 39 + 100 = 5053) ve sonuç doğru. Her
iki durumda da iş bitince supervisor `FINISH` diyerek akışı sonlandırdı.

---

## 7. Burada ne öğrendik?

Küçük bir örnekte multi-agent sistemlerin temel taşlarını gördük:

- **State + reducer:** Ortak hafıza ve `add_messages` ile geçmişi biriktirmek.
- **Node & edge:** İşi düğümlere bölmek ve aralarındaki akışı tanımlamak.
- **Conditional edge:** Bir fonksiyonun çıktısına göre dinamik dallanma.
- **Tools + ReAct agent:** Agent'a yetenek kazandırmak.
- **Structured output ile yönlendirme:** Supervisor'ın kararını güvenilir kılmak.
- **Streaming:** Akışı adım adım izlemek.

En önemlisi: tek bir dev prompt yerine, **küçük ve odaklı uzmanlar + bir
koordinatör** kurduk. Bu desen büyüdükçe çok daha iyi ölçeklenir.

---

## 8. Buradan nereye?

Bu iskeleti genişletmek çok kolay:

- **Yeni uzman ekle:** Örneğin bir `writer` (yazar) agent ekle, `MEMBERS`
  listesine ve `Router`'a dahil et — supervisor otomatik olarak onu da
  yönetmeye başlar.
- **Gerçek web search:** `web_search` aracını Tavily veya DuckDuckGo ile
  değiştir.
- **Hafıza (checkpointer):** Bir checkpointer ekleyerek konuşmaların kalıcı
  olmasını, kaldığı yerden devam etmesini sağla.
- **Human-in-the-loop:** Kritik adımlarda akışı durdurup kullanıcı onayı iste.

LangGraph'in güzelliği tam burada: bu eklemelerin hiçbiri mimariyi baştan
yazmanı gerektirmez; sadece yeni node'lar ve edge'ler eklersin.

---

İyi kodlamalar. Sorularını ve kurduğun agent'ları duymak isterim.

---

## Kaynaklar

- **Projenin tüm kaynak kodu (GitHub):**
  [github.com/kmalcok/quickstart2multiagentsystems](https://github.com/kmalcok/quickstart2multiagentsystems)
- **LangGraph resmî dokümantasyonu:**
  [docs.langchain.com/oss/python/langgraph/overview](https://docs.langchain.com/oss/python/langgraph/overview)
