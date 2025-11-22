### See also
hidden::true
```dataview
TABLE file.link AS Page, category, tags
FROM ""
WHERE contains(file.frontmatter["input-links"], "[[" + this.file.name + "]]")
SORT file.name
```

```markdown
<!--
#+BEGIN_QUERY
{
:title "Pages linking here via input-links"
:query [
:find (pull ?p [*])
:where
[?p :input-links (page "Base")]
]
}
#+END_QUERY
-->
```
