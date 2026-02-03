import streamlit as st
import datetime as dt
import hashlib
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="종맨틀", page_icon="🧩")

# 1) 모델 로딩 (캐시)
@st.cache_resource
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

model = load_model()

# 2) 단어 목록 불러오기
def load_words(path: str) -> list[str]:
    words = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                words.append(w)
    # 중복 제거(순서 유지)
    seen = set()
    out = []
    for w in words:
        if w not in seen:
            out.append(w)
            seen.add(w)
    return out

words = load_words("words.txt")

# 3) 오늘의 정답(날짜 기반, 매일 동일)
def daily_answer(words: list[str], date: dt.date) -> str:
    seed = f"{date.isoformat()}|mini-kkoma"
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    idx = int(h, 16) % len(words)
    return words[idx]

today = dt.date.today()
answer = daily_answer(words, today)

# 4) 유사도 점수 계산(0~100)
def similarity_score(guess: str, answer: str) -> float:
    emb_guess = model.encode([guess])
    emb_ans = model.encode([answer])
    sim = cosine_similarity(emb_guess, emb_ans)[0][0]  # -1~1 근처
    # 보기 좋게 0~100으로
    score = (sim + 1) * 50
    return round(score, 2)

# 상태(추측 기록)
if "guesses" not in st.session_state:
    st.session_state.guesses = []  # [{"word":..., "score":...}]

st.title("🧩 종맨틀")
st.caption("words.txt에서 단어를 뽑아 매일 정답이 바뀌어요. 단어를 입력해 점수를 올려보세요!")

guess = st.text_input("단어 입력", placeholder="예: 치킨, 계란, 학교...")

col1, col2 = st.columns([1, 1])
with col1:
    submitted = st.button("추측!")
with col2:
    reset = st.button("기록 초기화")

if reset:
    st.session_state.guesses = []
    st.rerun()

if submitted:
    g = (guess or "").strip()
    if not g:
        st.warning("단어를 입력해줘!")
    else:
        s = similarity_score(g, answer)
        st.session_state.guesses.append({"word": g, "score": s})

# 표시
if st.session_state.guesses:
    best = max(st.session_state.guesses, key=lambda x: x["score"])
    st.subheader("📌 현재 최고")
    st.write(f"**{best['word']}** : {best['score']}")

    st.subheader("🧾 추측 기록 (점수 높은 순)")
    rows = sorted(st.session_state.guesses, key=lambda x: (-x["score"], x["word"]))
    st.table(rows)

    if any(x["word"] == answer for x in st.session_state.guesses):
        st.success(f"정답! 오늘의 정답은 **{answer}** 🎉")
else:
    st.info("아직 추측이 없어요. 단어를 입력하고 '추측!'을 눌러봐요.")
