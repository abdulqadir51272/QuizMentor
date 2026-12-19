# QuizMentor 🎓
AI study coach: paste notes -> quiz -> grading -> weak topics -> adaptive retest.
Explanations in your own language. Built with Python, Streamlit and Groq (Llama 3.3).

## Run
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env           # Windows: copy .env.example .env  -> then add your key
streamlit run app.py
```
You can also paste the key in the app sidebar instead of using `.env`.
