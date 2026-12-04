"""
Data Cleaning and Feature Preprocessing Pipeline
Project: E-Commerce Customer Churn & Purchasing Behavior
Course: CIS7204 Data Science and Data Visualization
Team: Team 05

This script implements:
1. Multi-table merging across orders, customers, reviews, items, payments, and products.
2. Data cleaning (type casting, handling missing values, filtering anomalies and invalid orders).
3. Indicator:
   - Delivery duration, delay metrics, delivery status.
   - Review score indicators and sentiment categories.
   - Discount/voucher rates and freight ratios.
   - Customer-level RFM metrics, repeat purchase flags, and churn status (90d / 180d).
4. Exports two cleaned master tables:
   - cleaned_orders_features.csv (Order level)
   - cleaned_customer_features.csv (Customer level)
"""

import os
import pandas as pd
import numpy as np

def run_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'olist_ecommerce')
    
    print("=" * 60)
    print("STEP 1: Loading raw datasets from", data_dir)
    print("=" * 60)
    
    orders = pd.read_csv(os.path.join(data_dir, 'olist_orders_dataset.csv'))
    customers = pd.read_csv(os.path.join(data_dir, 'olist_customers_dataset.csv'))
    items = pd.read_csv(os.path.join(data_dir, 'olist_order_items_dataset.csv'))
    payments = pd.read_csv(os.path.join(data_dir, 'olist_order_payments_dataset.csv'))
    reviews = pd.read_csv(os.path.join(data_dir, 'olist_order_reviews_dataset.csv'))
    products = pd.read_csv(os.path.join(data_dir, 'olist_products_dataset.csv'))
    trans = pd.read_csv(os.path.join(data_dir, 'product_category_name_translation.csv'))
    
    print(f"Loaded: orders={orders.shape}, customers={customers.shape}, items={items.shape}, payments={payments.shape}, reviews={reviews.shape}")
   
    print("STEP 2: Pre-aggregating Order-level sub-tables (Items, Payments, Reviews)")

    
    # 2.1 Items + Products + Translation
    items_prod = items.merge(products[['product_id', 'product_category_name', 'product_weight_g']], on='product_id', how='left')
    items_prod = items_prod.merge(trans, on='product_category_name', how='left')
    items_prod['category_english'] = items_prod['product_category_name_english'].fillna('other')
    
    order_items_agg = items_prod.groupby('order_id').agg(
        item_count=('order_item_id', 'count'),
        total_items_price=('price', 'sum'),
        total_freight_value=('freight_value', 'sum'),
        avg_item_price=('price', 'mean'),
        total_weight_g=('product_weight_g', 'sum'),
        main_category=('category_english', lambda x: x.mode()[0] if not x.empty else 'other')
    ).reset_index()
    
    # 2.2 Payments & Discount / Voucher calculation
    payments_agg = payments.groupby('order_id').agg(
        total_payment=('payment_value', 'sum'),
        voucher_payment=('payment_value', lambda x: x[payments.loc[x.index, 'payment_type'] == 'voucher'].sum()),
        max_installments=('payment_installments', 'max'),
        payment_types_used=('payment_type', lambda x: x.nunique()),
        primary_payment_type=('payment_type', lambda x: x.mode()[0] if not x.empty else 'unknown')
    ).reset_index()
    
    payments_agg['voucher_discount_rate'] = (payments_agg['voucher_payment'] / payments_agg['total_payment']).fillna(0)
    # Clip any numerical edge cases to [0, 1]
    payments_agg['voucher_discount_rate'] = payments_agg['voucher_discount_rate'].clip(0.0, 1.0)
    payments_agg['has_voucher_discount'] = (payments_agg['voucher_payment'] > 0).astype(int)
    
    # 2.3 Reviews aggregation
    reviews_agg = reviews.groupby('order_id').agg(
        review_score=('review_score', 'mean'),
        review_count=('review_id', 'count'),
        has_review_comment=('review_comment_message', lambda x: int(x.notna().any()))
    ).reset_index()
    
    reviews_agg['is_bad_review'] = (reviews_agg['review_score'] <= 2).astype(int)
    reviews_agg['is_good_review'] = (reviews_agg['review_score'] >= 4).astype(int)
    print("STEP 3: Merging Master Orders Table and Cleaning")
    
    # 3.1 Filtering valid delivered orders
    initial_count = len(orders)
    # Only analyze delivered orders with completed delivery timestamps
    df_orders = orders[orders['order_status'] == 'delivered'].copy()
    print(f"Filtered for order_status == 'delivered': {initial_count} -> {len(df_orders)}")
    
    # Drop records where delivered customer date is null
    df_orders = df_orders.dropna(subset=['order_delivered_customer_date', 'order_purchase_timestamp'])
    print(f"After dropping null delivery timestamps: {len(df_orders)}")
    
    # 3.2 Datetime Conversion
    time_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]
    for col in time_cols:
        df_orders[col] = pd.to_datetime(df_orders[col])
        
    # 3.3 Merge customer, items, payments, reviews
    df_orders = df_orders.merge(customers[['customer_id', 'customer_unique_id', 'customer_city', 'customer_state']], on='customer_id', how='left')
    df_orders = df_orders.merge(order_items_agg, on='order_id', how='left')
    df_orders = df_orders.merge(payments_agg, on='order_id', how='left')
    df_orders = df_orders.merge(reviews_agg, on='order_id', how='left')
    
    # Impute missing values for orders missing items or reviews
    df_orders['item_count'] = df_orders['item_count'].fillna(1).astype(int)
    df_orders['total_items_price'] = df_orders['total_items_price'].fillna(df_orders['total_payment'])
    df_orders['total_freight_value'] = df_orders['total_freight_value'].fillna(0.0)
    df_orders['freight_ratio'] = (df_orders['total_freight_value'] / (df_orders['total_items_price'] + df_orders['total_freight_value'])).fillna(0).clip(0, 1)
    df_orders['main_category'] = df_orders['main_category'].fillna('other')
    df_orders['has_voucher_discount'] = df_orders['has_voucher_discount'].fillna(0).astype(int)
    df_orders['voucher_discount_rate'] = df_orders['voucher_discount_rate'].fillna(0.0)
    
    # Impute review_score if missing with median (most orders have reviews)
    if df_orders['review_score'].isna().any():
        median_score = df_orders['review_score'].median()
        df_orders['review_score'] = df_orders['review_score'].fillna(median_score)
        df_orders['is_bad_review'] = (df_orders['review_score'] <= 2).astype(int)
        df_orders['is_good_review'] = (df_orders['review_score'] >= 4).astype(int)
    
    print("STEP 4: Engineering Order-Level Delivery Features")
    
    # 4.1 Delivery Duration in Days
    df_orders['delivery_duration_days'] = (
        df_orders['order_delivered_customer_date'] - df_orders['order_purchase_timestamp']
    ).dt.total_seconds() / 86400.0
    
    df_orders['estimated_duration_days'] = (
        df_orders['order_estimated_delivery_date'] - df_orders['order_purchase_timestamp']
    ).dt.total_seconds() / 86400.0
    
    # Delay days (positive = late, negative/zero = on time or early)
    df_orders['delivery_delay_days'] = (
        df_orders['order_delivered_customer_date'] - df_orders['order_estimated_delivery_date']
    ).dt.total_seconds() / 86400.0
    
    df_orders['is_delayed'] = (df_orders['order_delivered_customer_date'] > df_orders['order_estimated_delivery_date']).astype(int)
    
    # 4.2 Anomaly removal (negative delivery duration is physically impossible error)
    valid_mask = (df_orders['delivery_duration_days'] >= 0) & (df_orders['delivery_duration_days'] <= 180)
    print(f"Dropping anomalies: {len(df_orders) - valid_mask.sum()} invalid duration rows removed.")
    df_orders = df_orders[valid_mask].copy()
    
    # Format floating point features
    df_orders['delivery_duration_days'] = df_orders['delivery_duration_days'].round(2)
    df_orders['estimated_duration_days'] = df_orders['estimated_duration_days'].round(2)
    df_orders['delivery_delay_days'] = df_orders['delivery_delay_days'].round(2)
    df_orders['voucher_discount_rate'] = df_orders['voucher_discount_rate'].round(4)
    df_orders['freight_ratio'] = df_orders['freight_ratio'].round(4)
    df_orders['review_score'] = df_orders['review_score'].round(2)

    print("STEP 5: Engineering Customer-Level Features (RFM, Repeat Purchase & Churn)")
    
    # Snapshot date for recency calculation: 1 day after the latest purchase date in the dataset
    snapshot_date = df_orders['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
    print("Reference snapshot date for RFM:", snapshot_date)
    
    cust_agg = df_orders.groupby('customer_unique_id').agg(
        order_count=('order_id', 'count'),
        first_purchase_date=('order_purchase_timestamp', 'min'),
        last_purchase_date=('order_purchase_timestamp', 'max'),
        total_spent=('total_payment', 'sum'),
        avg_order_value=('total_payment', 'mean'),
        avg_delivery_duration_days=('delivery_duration_days', 'mean'),
        max_delivery_delay_days=('delivery_delay_days', 'max'),
        has_experienced_delay=('is_delayed', 'max'),
        avg_review_score=('review_score', 'mean'),
        min_review_score=('review_score', 'min'),
        has_given_bad_review=('is_bad_review', 'max'),
        avg_voucher_discount_rate=('voucher_discount_rate', 'mean'),
        has_used_voucher=('has_voucher_discount', 'max'),
        avg_freight_ratio=('freight_ratio', 'mean'),
        customer_state=('customer_state', lambda x: x.mode()[0] if not x.empty else 'unknown'),
        customer_city=('customer_city', lambda x: x.mode()[0] if not x.empty else 'unknown')
    ).reset_index()
    
    # RFM metrics:
    # Recency: days since last purchase
    cust_agg['recency_days'] = ((snapshot_date - cust_agg['last_purchase_date']).dt.total_seconds() / 86400.0).round(1)
    
    # Frequency: order_count
    # Monetary: total_spent
    
    # Customer lifespan: days between first and last purchase
    cust_agg['customer_lifespan_days'] = ((cust_agg['last_purchase_date'] - cust_agg['first_purchase_date']).dt.total_seconds() / 86400.0).round(1)
    
    # Target 1: Repeat buyer (Classification target: 1 = repeated purchase, 0 = one-time buyer)
    cust_agg['is_repeat_customer'] = (cust_agg['order_count'] > 1).astype(int)
    
    # Target 2: Churn definitions (RFM-based thresholds)
    # Churned 180d: hasn't purchased in the last 180 days
    cust_agg['is_churned_180d'] = (cust_agg['recency_days'] > 180).astype(int)
    cust_agg['is_churned_90d'] = (cust_agg['recency_days'] > 90).astype(int)
    
    # Round float columns
    cust_agg['total_spent'] = cust_agg['total_spent'].round(2)
    cust_agg['avg_order_value'] = cust_agg['avg_order_value'].round(2)
    cust_agg['avg_delivery_duration_days'] = cust_agg['avg_delivery_duration_days'].round(2)
    cust_agg['max_delivery_delay_days'] = cust_agg['max_delivery_delay_days'].round(2)
    cust_agg['avg_review_score'] = cust_agg['avg_review_score'].round(2)
    cust_agg['min_review_score'] = cust_agg['min_review_score'].round(2)
    cust_agg['avg_voucher_discount_rate'] = cust_agg['avg_voucher_discount_rate'].round(4)
    cust_agg['avg_freight_ratio'] = cust_agg['avg_freight_ratio'].round(4)
    
    print(f"Customer level dataset created: {cust_agg.shape}")
    print("Repeat customer distribution:")
    print(cust_agg['is_repeat_customer'].value_counts(normalize=True))
    print("\nChurn 180d distribution:")
    print(cust_agg['is_churned_180d'].value_counts(normalize=True))

    print("STEP 6: Exporting Processed Master Files")

    
    orders_output_path = os.path.join(base_dir, 'cleaned_orders_features.csv')
    cust_output_path = os.path.join(base_dir, 'cleaned_customer_features.csv')
    
    df_orders.to_csv(orders_output_path, index=False)
    cust_agg.to_csv(cust_output_path, index=False)
    
    print(f"Successfully saved Order-level dataset to:\n  -> {orders_output_path} ({os.path.getsize(orders_output_path) / 1024 / 1024:.2f} MB)")
    print(f"Successfully saved Customer-level dataset to:\n  -> {cust_output_path} ({os.path.getsize(cust_output_path) / 1024 / 1024:.2f} MB)")
    print("PIPELINE COMPLETED SUCCESSFULLY!")

if __name__ == '__main__':
    run_pipeline()
