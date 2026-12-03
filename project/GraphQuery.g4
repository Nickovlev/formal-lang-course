grammar GraphQuery;

prog : stmt* EOF_MARKER? EOF ;

stmt : bind | add | remove | declare ;

declare : 'let' VAR 'is' 'graph' ;
bind : 'let' VAR '=' expr ;
remove : 'remove' ('vertex' | 'edge' | 'vertices') expr 'from' VAR ;
add : 'add' ('vertex' | 'edge') expr 'to' VAR ;

expr : NUM | CHAR | VAR | edge_expr | set_expr | regexp | select ;
set_expr : '[' expr (',' expr)* ']' ;
edge_expr : '(' expr ',' expr ',' expr ')' ;

regexp : intersection ('|' intersection)* ;
intersection : concatenation ('&' concatenation)* ;
concatenation : repetition ('.' repetition)* ;
repetition : regexp_atom ('^' repeat_range)* ;
regexp_atom : CHAR | VAR | '(' regexp ')' ;
repeat_range : '[' NUM '..' NUM? ']' ;

select
    : v_filter? v_filter? 'return' VAR (',' VAR)?
      'where' VAR 'reachable' 'from' VAR 'in' VAR 'by' expr
    ;
v_filter : 'for' VAR 'in' expr ;

VAR : [a-z] [a-z0-9]* ;
NUM : '0' | [1-9] [0-9]* ;
CHAR : '"' [a-z] '"' ;
EOF_MARKER : '<EOF>' ;
WS : [ \t\r\n]+ -> skip ;
