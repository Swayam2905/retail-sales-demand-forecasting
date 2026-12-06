let
    Source = Csv.Document(File.Contents(DataFolder & "fact_model_metrics.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"model", type text}, {"split", type text}, {"MAE", type number}, {"RMSLE", type number}}, "en-US")
in
    Typed
