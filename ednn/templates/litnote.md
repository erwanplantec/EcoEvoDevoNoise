--- 
Title: "{{title | escape}}" 
Year: {{date | format("YYYY")}} 
Authors: {{authors}} 
Tags: [{% for t in tags %}{{t.tag}}{% if not loop.last %}, {% endif %}{% endfor %}] 

---
