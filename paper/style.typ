// Page layout of the report.

#let paper(title: none, subtitle: none, author: "", abstract: none, body) = {
  set document(title: title, author: author, date: none)
  set page(paper: "a4", margin: (x: 1.6cm, y: 1.7cm), columns: 2, numbering: "1")
  set columns(gutter: 0.6cm)
  set text(font: "Libertinus Serif", size: 9.8pt, lang: "en", region: "GB")
  set par(justify: true, leading: 0.52em, spacing: 0.85em)
  set heading(numbering: "1.1")
  show heading: set block(above: 1em, below: 0.6em)
  show heading.where(level: 1): set text(size: 11.5pt)
  show heading.where(level: 2): set text(size: 10pt)
  set table(stroke: none, inset: (x: 3pt, y: 2.4pt))
  show table: set text(size: 8.3pt)
  show table: set par(justify: false)
  show figure.caption: set text(size: 8.6pt)
  show figure.where(kind: table): set figure.caption(position: top)
  show link: set text(fill: rgb("#1a5fb4"))

  place(top + center, scope: "parent", float: true)[
    #text(size: 16pt, weight: "bold", title) \
    #v(0.1em)
    #text(size: 11pt, subtitle) \
    #v(0.2em)
    #text(size: 10.5pt, author)
    #v(0.4em)
    #block(width: 88%, inset: (bottom: 0.4em))[
      #set align(left)
      *Abstract.* #abstract
    ]
  ]

  body
}
