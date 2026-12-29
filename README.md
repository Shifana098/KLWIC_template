# VyapaarIQ 2.0 – AI-Powered MSME Decision Intelligence & Risk Prevention System

**KLWIC Business Analytics Hackathon**  
**Theme:** Empowering MSMEs through Data-Driven Intelligence

## Basic Details

**Team Name:** [Enter your team name]

**Team Members:**

- Shifana E M – S8, Artificial Intelligence and Data Science, Ilahia College of Engineering & Technology
- Fariza Noushad  - S8, Artificial Intelligence and Data Science, Ilahia College of Engineering & Technology

**Hosted Project Link:** Not deployed yet. The project currently runs locally using Streamlit.

## Project Description

VyapaarIQ 2.0 is an AI-powered business intelligence and decision-support system designed to help Micro, Small and Medium Enterprises (MSMEs), particularly grocery stores and supermarkets.

It analyses business data to detect potential risks, prevent inventory problems, forecast sales, monitor cash flow and provide actionable recommendations to improve business decisions and profitability.

## Problem Statement

Small and medium-sized businesses often depend on manual calculations and experience to manage their daily operations. This can result in unsold inventory, unexpected stock shortages, poor pricing decisions and cash-flow problems.

Many MSMEs do not have access to affordable intelligent analytical tools that can identify business risks early and suggest preventive actions.

## Proposed Solution

VyapaarIQ 2.0 provides an integrated business intelligence platform that transforms business data into meaningful insights and practical decisions.

The system combines machine learning-based sales forecasting, inventory analysis, financial risk monitoring and an intelligent business action engine to identify potential problems and recommend suitable solutions.

Unlike ordinary dashboards that mainly display historical statistics, VyapaarIQ focuses on identifying problems and suggesting actions before they become major business losses.

## Key Features

- **Dead Stock and Financial Loss Detector:** Identifies slow-moving and non-moving products, estimates the money locked in unsold inventory and suggests discounts, bundles and promotional strategies.
- **Smart Inventory Planner:** Estimates product demand and recommends reorder quantities to reduce overstocking and stock shortages.
- **Cash Flow Risk Monitor:** Evaluates available cash, operating expenses and estimated financial requirements to identify potential cash shortages.
- **Pricing and Profit Simulator:** Allows business owners to experiment with different selling prices and compare their potential revenue and gross profit.
- **AI Business Risk and Action Engine:** Detects business risks, prioritises critical issues and generates actionable recommendations.
- **Sales Forecasting:** Uses machine learning to forecast future sales based on historical sales information.
- **Customer Insights:** Analyses customer purchasing patterns and sales behaviour.
- **Profit Analytics:** Provides insights into revenue, costs and business profitability.

## Technical Details

- **Languages:** Python
- **Frameworks and Libraries:** Streamlit, Pandas, NumPy, Plotly, Scikit-learn, OpenPyXL
- **Database and Tools:** CSV and Excel files, Visual Studio Code, Git and GitHub.

### System Architecture

1. **Data Input:** Business data such as sales, inventory, products and financial information are provided through sample data or uploaded files.
2. **Data Processing:** Pandas and NumPy clean, organise and process the input data.
3. **Analytics and Machine Learning:** Machine learning models analyse historical sales and generate forecasts.
4. **Risk Detection:** Analytical rules identify potential inventory, pricing and cash-flow risks.
5. **Recommendation Engine:** The system prioritises identified problems and suggests suitable business actions.
6. **Dashboard:** Streamlit presents the results through interactive charts, business metrics and recommendations.

## Data Analytics and AI

- **Dataset:** Synthetic business data generated for demonstration and testing. The system is designed to support analysis of suitable real business data as well.
- **Data Analysis:** Uses Pandas and NumPy to process and analyse sales, inventory, product and financial information.
- **AI and Forecasting:** Uses a Random Forest Regression model for sales forecasting. A time-ordered holdout approach is used to evaluate forecasting performance. The business risk and action engine uses rule-based analytical logic.
- **Insights and Recommendations:** Identifies dead stock, potential stock shortages, financial risks and pricing opportunities. It provides recommendations such as inventory adjustments, reorder planning, discounts and promotional strategies.

## Business Impact

VyapaarIQ 2.0 aims to help MSMEs reduce unnecessary inventory costs, prevent stock shortages, improve cash-flow awareness and make better pricing and purchasing decisions.

By combining forecasting, risk detection and actionable recommendations in one platform, it can help small business owners make more informed decisions without requiring advanced technical knowledge.

The system is developed as an accessible and scalable prototype that can be adapted to different small-business environments. Real-world implementation would require actual business records and validation using real MSME data.

## Installation and Setup

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/VyapaarIQ.git
cd VyapaarIQ
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the virtual environment**

For Windows:

```bash
venv\Scripts\activate
```

**4. Install the required libraries**

```bash
pip install -r requirements.txt
```

### Run

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser.

**Configuration:** No API keys are required for the current prototype. Sample synthetic data is used for demonstration.

## Screenshots

### Dashboard

<img width="1912" height="928" alt="image" src="https://github.com/user-attachments/assets/63f02524-ad40-4671-b752-14a68657127d" />


*The main dashboard displays business performance, sales analytics, financial indicators and important business insights.*

### Key Feature – Business Risk and Action Engine

<img width="1195" height="527" alt="image" src="https://github.com/user-attachments/assets/ade961ef-64ff-4352-a154-3631f647946c" />


*Identifies potential business risks, highlights critical issues and provides practical recommendations to support decision-making.*

## Project Demo

Not available yet.

## Team Contributions

- **Shifana E M:** Project development and Python implementation.
- **Fariza Noushad:**  Streamlit dashboard development and Git


---

**Built at the KLWIC Business Analytics Hackathon.**
