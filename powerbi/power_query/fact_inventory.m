let
    Source = Csv.Document(File.Contents(DataFolder & "fact_inventory.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"store_id", type text}, {"product_id", type text}, {"region", type text}, {"category", type text}, {"forecast_demand_16d", type number}, {"forecast_demand_lead_time", type number}, {"current_inventory", Int64.Type}, {"sigma_daily", type number}, {"avg_daily_forecast", type number}, {"safety_stock", type number}, {"reorder_point", type number}, {"target_stock", type number}, {"suggested_reorder_qty", Int64.Type}, {"days_of_cover", type number}, {"excess_units", Int64.Type}, {"projected_stockout_date", type date}, {"status", type text}}, "en-US")
in
    Typed
