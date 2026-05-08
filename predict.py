{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "a931f55f-e739-4429-a6f4-6f72c2fee33c",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[1]\n",
      "Customer will churn\n"
     ]
    }
   ],
   "source": [
    "import pandas as pd\n",
    "import joblib\n",
    "\n",
    "# Load Model\n",
    "loaded_model = joblib.load(\"churn_model.pkl\")\n",
    "\n",
    "# Load Feature Names\n",
    "feature_names = joblib.load(\"feature_names.pkl\")\n",
    "\n",
    "# Customer Data \n",
    "customer_data = {\n",
    "    \"gender\": 1,\n",
    "    \"SeniorCitizen\": 0,\n",
    "    \"Partner\": 1,\n",
    "    \"Dependents\": 0,\n",
    "    \"tenure\": 5,\n",
    "    \"PhoneService\": 1,\n",
    "    \"MultipleLines\": 0,\n",
    "    \"InternetService\": 1,\n",
    "    \"OnlineSecurity\": 0,\n",
    "    \"OnlineBackup\": 1,\n",
    "    \"DeviceProtection\": 0,\n",
    "    \"TechSupport\": 1,\n",
    "    \"StreamingTV\": 0,\n",
    "    \"StreamingMovies\": 1,\n",
    "    \"Contract\": 0,\n",
    "    \"PaperlessBilling\": 1,\n",
    "    \"PaymentMethod\": 2,\n",
    "    \"MonthlyCharges\": 70.35,\n",
    "    \"TotalCharges\": 350.50\n",
    "}\n",
    "\n",
    "features_df = pd.DataFrame([customer_data])\n",
    "\n",
    "prediction = loaded_model.predict(features_df)\n",
    "print(prediction)\n",
    "\n",
    "if prediction[0] == 1:\n",
    "    print(\"Customer will churn\")\n",
    "else:\n",
    "    print(\"Customer will stay\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "48293773-abb5-4f36-a4cc-0e5d849fb145",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.14.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
