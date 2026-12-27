// Numbers and table cells, read from the files in results/ when the report is compiled.

#let _read(name) = csv("/results/" + name, row-type: dictionary)
#let _summary = _read("summary.csv")
#let _worth = _read("worth.csv")
#let _differences = _read("differences.csv")
#let _drift = _read("drift_relation.csv")
#let _same-day = _read("same_day.csv")
#let _pairs = _read("pairs.csv")

#let early = "1-7"
#let late = "8+"

// The one row that has all the wanted values.
#let _find(rows, wanted) = {
  let found = rows.filter(row => wanted.pairs().all(((key, value)) => row.at(key) == value))
  assert(found.len() == 1, message: "not exactly one row for " + repr(wanted))
  found.first()
}

// A number with a fixed number of digits and a real minus sign.
#let fmt(value, digits: 2) = {
  let scale = calc.pow(10, digits)
  let number = calc.round(float(value) * scale)
  let sign = if number < 0 { "−" } else { "" }
  let whole = str(int(calc.quo(calc.abs(number), scale)))
  if digits == 0 { return sign + whole }
  let rest = str(int(calc.rem(calc.abs(number), scale)))
  sign + whole + "." + "0" * (digits - rest.len()) + rest
}

#let _row(set-name, decoder, method, days, labelled, control, rescaled) = _find(_summary, (
  "set": set-name, decoder: decoder, method: method, days: days,
  labelled: str(labelled), control: control, rescaled: str(rescaled),
))

#let r2(set-name, method, days: late, decoder: "ridge", labelled: 0, control: "none", rescaled: 1) = {
  fmt(_row(set-name, decoder, method, days, labelled, control, rescaled).r2)
}

// R² with its 95 % interval.
#let r2i(set-name, method, days: late, decoder: "ridge", labelled: 0) = {
  let row = _row(set-name, decoder, method, days, labelled, "none", 1)
  [#fmt(row.r2) #text(size: 0.85em)[\[#fmt(row.r2_low), #fmt(row.r2_high)\]]]
}

#let angle(set-name, method, days: late, decoder: "ridge", labelled: 0) = {
  fmt(_row(set-name, decoder, method, days, labelled, "none", 1).angle_deg, digits: 0)
}

#let _worth-row(set-name, method, days, decoder, labelled) = _find(_worth, (
  "set": set-name, rescaled: "1", decoder: decoder, method: method, days: days,
  labelled: str(labelled),
))

#let worth(set-name, method, days: late, decoder: "ridge", labelled: 0) = {
  _worth-row(set-name, method, days, decoder, labelled).worth
}

#let worth-range(set-name, method, days: late, decoder: "ridge", labelled: 0) = {
  let row = _worth-row(set-name, method, days, decoder, labelled)
  if row.worth_low == row.worth_high { row.worth } else {
    [#row.worth #text(size: 0.85em)[\[#row.worth_low, #row.worth_high\]]]
  }
}

// A worth below the learning curve, for running text.
#let in-words(value) = if value.starts-with("<") { "fewer than " + value.slice(1) } else { value }

#let _difference(set-name, comparison, days, decoder) = _find(_differences, (
  "set": set-name, decoder: decoder, comparison: comparison, days: days,
))

#let diff(set-name, comparison, days: late, decoder: "ridge") = {
  fmt(_difference(set-name, comparison, days, decoder).difference)
}

#let diffi(set-name, comparison, days: late, decoder: "ridge") = {
  let row = _difference(set-name, comparison, days, decoder)
  [#fmt(row.difference) #text(size: 0.85em)[\[#fmt(row.low), #fmt(row.high)\]]]
}

// Measures of drift, by days between ("same_day", "1-7", ..., "1+").
#let drift(set-name, measure, column, factor: 1, digits: 0) = {
  let row = _find(_drift, ("set": set-name, measure: measure))
  fmt(factor * float(row.at(column)), digits: digits)
}

// Mean over the days of a set of the R² on the same day.
#let same-day(set-name, decoder) = {
  if decoder == "recurrent" {
    let values = _pairs.filter(row => (
      row.set == set-name and row.rescaled == "1" and row.control == "none"
        and row.decoder == decoder and row.method == "nothing" and row.days == "0"
    )).map(row => float(row.r2))
    fmt(values.sum() / values.len())
  } else {
    let values = _same-day.filter(row => row.set == set-name and row.decoder == decoder)
    fmt(values.map(row => float(row.r2)).sum() / values.len())
  }
}
