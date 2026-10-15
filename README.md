### E-commerce User Growth, Repurchase and Retention Analysis

This repository contains my data analysis project for CISC7204 Practice 09. In this project, I look at real purchase records from Olist, an e-commerce platform in Brazil, to see how sales grew over two years, how often customers return, and who the most valuable buyers are.

### 1. Research Question

When running an online store, getting new customers is expensive, so keeping existing customers is important. My main research questions for this project are:

- Sales Growth: How did sales and orders trend over time? What was the impact of major shopping events like Black Friday?
- Repurchase Rate: How many customers actually came back for a second purchase? How do repeat buyers compare to one-time buyers?
- Cohort Retention: When we group users by the month of their first purchase, how well does the platform retain them over 12 months?
- Customer Segmentation (RFM): How can we divide customers into practical groups using Recency, Frequency, and Monetary value to see where revenue comes from?

### 2. Dataset Source and Usage Permissions

- Source: Brazilian E-Commerce Public Dataset by Olist on Kaggle (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- License / Permissions: CC BY-NC-SA 4.0
- Usage: This dataset is used strictly for academic and educational purposes as part of university coursework. No private user information, passwords, or API keys are included in this repository.

### 3. Methods and Tools

- Tools: Python 3, pandas, numpy, matplotlib, seaborn, Jupyter Notebook.
- Data preparation:
  - Filtered for delivered orders (order_status == 'delivered') so we only count completed sales and exclude canceled or unavailable orders.
  - Converted purchase timestamps to datetime.
  - Merged orders, order items, customer details, and English product category translations.
  - Used customer_unique_id to track real unique individuals rather than per-order customer_id.
- Analysis:
  - Monthly GMV and order volume trend analysis.
  - Customer repurchase rate and average spending comparison between single and repeat buyers.
  - Monthly cohort retention analysis across a 12-month window.
  - RFM customer segmentation into 8 practical groups based on median thresholds.
- Visualization:
  - Monthly GMV and order volume dual-axis trend line chart.
  - Single vs repeat buyer composition donut chart and average spending comparison bar chart.
  - 12-month cohort retention rate heatmap.
  - Headcount and total revenue contribution horizontal bar charts across RFM customer segments.
  - Top 10 product categories by total GMV horizontal bar chart.

### 4. Key Findings

1. Low repurchase rate is influenced by product categories: Only 2.98% (2,742 people) of customers made more than one purchase, while 97.02% of users bought just once and never returned. This is closely related to the platform's product mix, which mainly focuses on durable goods like furniture, watches, and home decor, rather than high-frequency consumables like fresh food or daily necessities.
2. Repeat buyers are very valuable: Repeat buyers spend an average of 265.80 reais, almost double the 137.14 reais spent by one-time buyers. Even though repeat customers make up a tiny fraction of all users, their lifetime value is significantly higher.
3. Black Friday brings back old users and drives peak sales: Sales steadily increased overall between 2017 and 2018, peaking during Black Friday in November 2017 with 973,978 reals in merchandise transaction amount and 7,187 orders. The retention heatmap also shows that during the big sale in November 2017, multiple past cohorts showed noticeable return peaks.
4. Revenue is concentrated among two types of one-time buyers: In the RFM model, Potential Loyalists (recent high-spenders) and About to Sleep customers (older high-spenders) together contribute 78.0% of total platform sales. Champions make up only 1.4% of users (1,305 customers), but have the highest average spending (over 300 reais per customer). Timely cross-selling before high-value buyers drift away is the most valuable growth opportunity.

### 5. Limitations

1. No website traffic or browsing data: The dataset only records completed orders, so we cannot observe user browsing behavior or cart abandonment rates.
2. Missing platform marketing cost data: There is no data on customer acquisition costs (CAC) or ad spend, making it impossible to calculate the real ROI of marketing campaigns.
3. Early data scope: The data only goes up to the end of 2018, so it does not reflect later trends in Brazilian e-commerce or improvements in logistics.

### 6. How to Reproduce the Analysis

1. Clone or download this repository:
git clone https://github.com/wangcui92/data-science-project.git
cd data-science-project

2. Install the required Python dependencies:
pip install -r requirements.txt

3. Download the Olist dataset CSV files from Kaggle and place them in the notebooks/ folder (alongside ecommerce_analysis.ipynb):
- olist_orders_dataset.csv
- olist_order_items_dataset.csv
- olist_customers_dataset.csv
- olist_products_dataset.csv
- product_category_name_translation.csv

4. Open and run the analysis notebook:
jupyter notebook notebooks/ecommerce_analysis.ipynb

5. Run all cells in order from top to bottom.

### 7. Project Structure

- notebooks/: analysis notebook and datasets
- images/: data visualization outputs
- requirements.txt: Python dependencies
- README.md: project documentation

### 8. Author

- Author: Wang Cui
- Student ID: mc641431
- Course: CISC7204 Data Science Practice
- GitHub: https://github.com/wangcui92