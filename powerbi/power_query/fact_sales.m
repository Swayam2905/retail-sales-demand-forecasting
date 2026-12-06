let
    Source = Csv.Document(File.Contents(DataFolder & "fact_sales.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"date", type date}, {"region", type text}, {"product_id", type text}, {"promotion_flag", Int64.Type}, {"units_sold", Int64.Type}, {"revenue", type number}, {"cost", type number}, {"profit", type number}, {"gross_revenue", type number}, {"discount_value", type number}, {"store_days", Int64.Type}, {"stockout_store_days", Int64.Type}}, "en-US")
in
    Typed
