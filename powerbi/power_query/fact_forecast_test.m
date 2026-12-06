let
    Source = Csv.Document(File.Contents(DataFolder & "fact_forecast_test.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"date", type date}, {"product_id", type text}, {"region", type text}, {"category", type text}, {"actual", type number}, {"seasonal_naive", type number}, {"moving_average", type number}, {"random_forest", type number}, {"lightgbm", type number}}, "en-US")
in
    Typed
