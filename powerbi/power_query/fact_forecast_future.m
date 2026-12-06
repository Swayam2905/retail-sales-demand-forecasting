let
    Source = Csv.Document(File.Contents(DataFolder & "fact_forecast_future.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"date", type date}, {"product_id", type text}, {"region", type text}, {"forecast_units", type number}, {"promotion_flag", Int64.Type}}, "en-US")
in
    Typed
