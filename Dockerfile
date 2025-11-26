FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# First run app.py to generate model.pkl
RUN python app.py

# Then run predict.py when starting container
CMD ["python", "predict.py"]
