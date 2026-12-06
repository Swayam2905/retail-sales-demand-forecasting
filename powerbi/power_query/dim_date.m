let
    StartDate = #date(2023, 1, 1),
    EndDate   = #date(2026, 1, 16),
    DayCount  = Duration.Days(EndDate - StartDate) + 1,
    Dates     = List.Dates(StartDate, DayCount, #duration(1, 0, 0, 0)),
    AsTable   = Table.FromList(Dates, Splitter.SplitByNothing(), {"Date"}, null, ExtraValues.Error),
    Typed     = Table.TransformColumnTypes(AsTable, {{"Date", type date}}),
    Year      = Table.AddColumn(Typed, "Year", each Date.Year([Date]), Int64.Type),
    MonthNo   = Table.AddColumn(Year, "Month Number", each Date.Month([Date]), Int64.Type),
    Month     = Table.AddColumn(MonthNo, "Month", each Date.ToText([Date], "MMM"), type text),
    YearMonth = Table.AddColumn(Month, "Year-Month", each Date.ToText([Date], "yyyy-MM"), type text),
    Quarter   = Table.AddColumn(YearMonth, "Quarter", each "Q" & Text.From(Date.QuarterOfYear([Date])), type text),
    Weekday   = Table.AddColumn(Quarter, "Weekday", each Date.ToText([Date], "ddd"), type text),
    WeekdayNo = Table.AddColumn(Weekday, "Weekday Number", each Date.DayOfWeek([Date], Day.Monday) + 1, Int64.Type),
    Weekend   = Table.AddColumn(WeekdayNo, "Is Weekend", each if [Weekday Number] >= 6 then "Weekend" else "Weekday", type text)
in
    Weekend
