"""Build and sandbox-test original two-package regression fixtures for native rollouts."""

import argparse
import json
import re
import secrets
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate_rollouts import SandboxExecutor, _hydrate_workspace, check_live_tasks
from prepare_tasks import (
    DEFAULT_HELDOUT_REPOS,
    EFFORTS,
    _prompt_sha256,
    check_contamination,
    summarize_manifest,
)

# One record per incident. The columns after the contract are the broken and
# corrected expressions in each package, then independent input/intermediate/output triples.
CATALOG = {
    "python": r"""
dsn|db|Remove the first driver prefix through :// then redact credentials through the last @.|s.split(':')[-1]|s.partition('://')[2]|s.split('@')[-1].split(':')[0]|s.rsplit('@',1)[-1]|pg://u@h:9,u@h:9,h:9;db://a@b@x,a@b@x,x;pg://host,host,host
identifier|db|Trim surrounding whitespace then quote SQL identifiers doubling embedded double quotes.|s.lstrip()|s.strip()|'"'+s+'"'|'"'+s.replace('"','""')+'"'| a"b ,a"b,"a""b"; name ,name,"name";x,x,"x"
webhook|http|Drop query parameters without changing case then percent-decode the path once preserving literal plus.|s.partition('?')[0].lower()|s.partition('?')[0]|urllib.parse.unquote_plus(s)|urllib.parse.unquote(s)|/A+B?q,/A+B,/A+B;/x%2520,/x%2520,/x%20;/a%20b,/a%20b,/a b
multipart|http|Read everything after the first equals sign trimmed then remove paired double quotes only.|s.split('=')[-1]|s.partition('=')[2].strip()|s.strip('"')|s[1:-1] if len(s)>1 and s[0]==s[-1]=='"' else s|boundary="a=b","a=b",a=b;b= "x,"x,"x;b=a,a,a
wheel|build|Take the filename before its first version dash then canonicalize runs of dot underscore or dash to a single lowercase dash separator.|s.split('-')[0]|s.rsplit('/',1)[-1].split('-')[0]|s.lower().replace('_','-')|re.sub(r'[-_.]+','-',s.lower())|dist/A__B-1.whl,A__B,a-b;d-x/Z.a-2.whl,Z.a,z-a;lib-3.whl,lib,lib
indent|compiler|Expand tabs at four-column stops then count leading spaces in the expanded source.|s.replace(chr(9),' '*4)|s.expandtabs(4)|str(s.count(' '))|str(len(s)-len(s.lstrip(' ')))| \tx y,    x y,4;\t x,     x,5;x y,x y,0
ack|async|Split a namespaced message at its last colon then increment its decimal offset and emit at least six digits.|s.split(':')[1]|s.rsplit(':',1)[1]|str(int(s)+1)|str(int(s)+1).zfill(6)|a:1:009,009,000010;b:999999,999999,1000000;x:0,0,000001
retry|async|Clamp a signed attempt number to 0 through 10 then compute delay in milliseconds starting at 75 and doubling up to 5000.|str(max(0,int(s)))|str(min(10,max(0,int(s))))|str(75*(1+int(s)))|str(min(5000,75*2**int(s)))|-2,0,75;4,4,1200;12,10,5000
responsefile|cli|Strip exactly one leading @ when present then expand only a leading ~/ using the fixed /work base.|s.lstrip('@')|s.removeprefix('@')|s.replace('~','/work')|'/work/'+s[2:] if s.startswith('~/') else s|@@x,@x,@x;@~/a,~/a,/work/a;d/~,d/~,d/~
dialect|compiler|Remove a single leading UTF-8 BOM then stop at the first SQL line comment marker and trim trailing whitespace.|s.strip()|s.removeprefix(chr(65279))|s.split('--')[-1]|s.partition('--')[0].rstrip()|\ufeffSELECT 1 -- hi,SELECT 1 -- hi,SELECT 1; x , x , x;y,y,y
""",
    "cpp": r"""
soname|build|Take the basename then retain through .so dropping any ABI suffix in valid library paths.|s.substr(s.find('/')+1)|s.substr(s.rfind('/')+1)|s.substr(0,s.find('.'))|s.substr(0,s.find(".so")+3)|usr/lib/a.so.2,a.so.2,a.so;b.c.so,b.c.so,b.c.so;/x.so.0,x.so.0,x.so
symbols|compiler|Strip a single ABI underscore then trim from the first @ version marker.|s.substr(1)|s.substr(s.starts_with('_'))|s.substr(0,s.rfind('@'))|s.substr(0,s.find('@'))|_read@@V,read@@V,read;main,main,main;__x@2,_x@2,_x
reljump|compiler|Decode signed decimal displacement as unsigned low byte then sign extend that byte for disassembly.|to_string(stoi(s)%256)|to_string(stoi(s)&255)|to_string(stoi(s)>128?stoi(s)-256:stoi(s))|to_string(stoi(s)>=128?stoi(s)-256:stoi(s))|-1,255,-1;384,128,-128;127,127,127
pagefile|db|Compute required 4096-byte pages rounded up then bitmap bytes rounded up at eight pages per byte.|to_string(stol(s)/4096)|to_string((stol(s)+4095)/4096)|to_string(stol(s)/8)|to_string((stol(s)+7)/8)|1,1,1;32768,8,1;32769,9,2;0,0,0
rowkey|db|Parse zero-padded decimal IDs ignoring leading zeros then produce a fixed eight-digit decimal key for IDs below 100 million.|to_string(stoi(s,nullptr,0))|to_string(stoi(s))|string(7-s.size(),'0')+s|string(8-s.size(),'0')+s|010,10,00000010;000,0,00000000;1234567,1234567,01234567
polltime|async|Convert nonnegative microseconds to milliseconds rounding upward then limit each poll to 250ms but allow zero.|to_string(stol(s)/1000)|to_string((stol(s)+999)/1000)|to_string(max(1,stoi(s)))|to_string(min(250,stoi(s)))|0,0,0;1001,2,2;251000,251,250
streamid|http|Clear the HTTP2 reserved high bit of a decimal uint32 stream ID then classify zero as connection and odd IDs as client.|to_string(stoul(s)&65535u)|to_string(stoul(s)&2147483647u)|s=="0"?"connection":stoul(s)%2?"server":"client"|s=="0"?"connection":stoul(s)%2?"client":"server"|2147483648,0,connection;65537,65537,client;4,4,server
authority|http|Extract the bracketed IPv6 host without brackets then append :443 enclosing the address in brackets.|s.substr(1,s.find(':')-1)|s.substr(1,s.find(']')-1)|s+":443"|"["+s+"]:443"|[::1]:90,::1,[::1]:443;[a:b::c],a:b::c,[a:b::c]:443;[::],::,[::]:443
depfile|build|Extract target before the first colon then escape every space in target names for Make.|s.substr(0,s.rfind(':'))|s.substr(0,s.find(':'))|s|regex_replace(s,regex(" "),string(1,92)+" ")|a b:c:d,a b,a\ b;x:y,x,x;one two three:z,one two three,one\ two\ three
hexdump|cli|Decode a two-digit hex byte then emit a printable ASCII character or dot outside 32 through 126.|to_string(stoi(s,nullptr,10))|to_string(stoi(s,nullptr,16))|stoi(s)>=32?string(1,char(stoi(s))):"."|stoi(s)>=32&&stoi(s)<=126?string(1,char(stoi(s))):"."|41,65,A;7f,127,.;20,32, ;00,0,.
""",
    "rust": r"""
lifetimes|compiler|Remove one initial apostrophe then classify static and underscore as reserved and everything else as named.|s.replace("'","")|s.strip_prefix("'").unwrap_or(s).to_owned()|if s=="static" {"reserved"} else {"named"}.to_owned()|if s=="static" || s=="_" {"reserved"} else {"named"}.to_owned()|'static,static,reserved;'_,_,reserved;''a,'a,named
rawident|compiler|Remove leading r# only then suffix a single underscore for keyword fn or type.|s.replace("r#","")|s.strip_prefix("r#").unwrap_or(s).to_owned()|s.replace("fn","fn_")|if s=="fn" || s=="type" {format!("{s}_")} else {s.to_owned()}|r#type,type,type_;fnx,fnx,fnx;ar#b,ar#b,ar#b;r#fn,fn,fn_
features|build|Split plus-separated feature names and sort lexically then remove duplicates while keeping sorted order.|s.to_owned()|{let mut v:Vec<_>=s.split('+').collect();v.sort();v.join("+")}|s.to_owned()|{let mut v:Vec<_>=s.split('+').collect();v.dedup();v.join("+")}|z+a+z,a+z+z,a+z;x,x,x;b+b+a,a+b+b,a+b
artifact|build|Drop a leading target/ then replace every path slash by two underscores without changing hyphens.|s.replace("target/","")|s.strip_prefix("target/").unwrap_or(s).to_owned()|s.replace("/","_")|s.replace("/","__")|target/a/b,a/b,a__b;x/target/t,x/target/t,x__target__t;test-x,test-x,test-x
bearer|http|Remove the first space-delimited scheme and trim surrounding whitespace then expose only the last four ASCII characters.|s.split(' ').last().unwrap().to_owned()|s.split_once(' ').unwrap().1.trim().to_owned()|s.chars().take(4).collect()|s[s.len().saturating_sub(4)..].to_owned()|Bearer abcdef ,abcdef,cdef;Basic xy,xy,xy;Bearer  012345,012345,2345
origin|http|Lowercase ASCII origin then strip a trailing :443 only for HTTPS.|s.to_owned()|s.to_ascii_lowercase()|s.replace(":443","")|if s.starts_with("https://"){s.strip_suffix(":443").unwrap_or(s).to_owned()}else{s.to_owned()}|HTTPS://A:443,https://a:443,https://a;http://B:443,http://b:443,http://b:443;https://t:4430,https://t:4430,https://t:4430
cursor|db|Decode hexadecimal cursor to decimal u32 then increment modulo 2^32 at the u32 boundary.|u32::from_str_radix(s,16).unwrap().min(65535).to_string()|u32::from_str_radix(s,16).unwrap().to_string()|s.parse::<u32>().unwrap().saturating_add(1).to_string()|s.parse::<u32>().unwrap().wrapping_add(1).to_string()|ffffffff,4294967295,0;A,10,11;10000,65536,65537
backlog|async|Subtract one active job from unsigned queue length saturating at zero then reserve next power of two slots with minimum one.|s.parse::<u32>().unwrap().wrapping_sub(1).to_string()|s.parse::<u32>().unwrap().saturating_sub(1).to_string()|s.to_owned()|s.parse::<u32>().unwrap().next_power_of_two().to_string()|0,0,1;4,3,4;9,8,8
cancellation|async|Read status before first slash and lowercase it then treat done and cancelled as terminal.|s.rsplit('/').next().unwrap().to_lowercase()|s.split('/').next().unwrap().to_lowercase()|if s=="done" {"stop"} else {"wait"}.to_owned()|if s=="done" || s=="cancelled" {"stop"} else {"wait"}.to_owned()|CANCELLED/user,cancelled,stop;Done,done,stop;pending/done,pending,wait
suffix|cli|Remove one trailing .gz then extract the final dot extension or empty for bare names.|s.replace(".gz","")|s.strip_suffix(".gz").unwrap_or(s).to_owned()|s.split('.').next().unwrap().to_owned()|s.rsplit_once('.').map_or("", ∣x∣ x.1).to_owned()|a.tar.gz,a.tar,tar;a.gz.old,a.gz.old,old;README,README,
""",
    "typescript": r"""
fragment|http|Drop everything from the first hash then encode the entire remaining path as a URI component.|s.split("#").pop()!|s.split("#")[0]|encodeURI(s)|encodeURIComponent(s)|a/b#f,a/b,a%2Fb;A B,A B,A%20B;x?y#f#e,x?y,x%3Fy
cookies|http|Read the value following the first equals sign then decode percent escapes without replacing plus.|s.split("=")[1]|s.slice(s.indexOf("=")+1)|decodeURIComponent(s.replace(/\+/g," "))|decodeURIComponent(s)|a=x=y,x=y,x=y;b=a+b,a+b,a+b;x=%2B,%2B,+
jsxattr|compiler|Convert data attribute suffix from kebab to camel case then prefix dataset. after removing data-.|s.replace(/-([a-z])/g,(_,c)=>c.toUpperCase())|"data-"+s.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase())|"dataset."+s|"dataset."+s.slice(5)|data-user-id,data-userId,dataset.userId;data-x,data-x,dataset.x;data-a-b-c,data-aBC,dataset.aBC
sourcemap|compiler|Convert one-based UTF16 source column to zero-based then zigzag encode the delta relative to column 10.|String(Number(s))|String(Number(s)-1)|String(Math.abs(Number(s)-10)*2)|String(Number(s)>=10?(Number(s)-10)*2:(10-Number(s))*2-1)|1,0,19;11,10,0;14,13,6
chunks|build|Remove terminal .js then drop only a final dot followed by eight lowercase hex characters.|s.split(".")[0]|s.replace(/\.js$/,"")|s.replace(/\..*$/,"")|s.replace(/\.[0-9a-f]{8}$/,"")|app.ui.abcdef01.js,app.ui.abcdef01,app.ui;v.js.map,v.js.map,v.js.map;main.js,main,main
workspace|build|Remove workspace: prefix then map wildcard to latest and preserve version operators.|s.split(":").pop()!|s.replace(/^workspace:/,"")|s.replace("*","latest")|s==="*"?"latest":s|workspace:*,*,latest;file:abc,file:abc,file:abc;workspace:1.*,1.*,1.*;workspace:^2,^2,^2
bigid|db|Normalize positive integer text exactly then multiply by 1000 without losing precision.|String(Number(s))|String(BigInt(s))|String(Number(s)*1000)|String(BigInt(s)*1000n)|9007199254740993,9007199254740993,9007199254740993000;001,1,1000;42,42,42000
nullfield|db|Trim payload then convert only uppercase NULL to JSON null and JSON quote all other values.|s.trimStart()|s.trim()|s.toUpperCase()==="NULL"?"null":JSON.stringify(s)|s==="NULL"?"null":JSON.stringify(s)| NULL ,NULL,null;null,null,"null";0,0,"0"
debounce|async|Floor decimal delay then clamp to the signed 32 bit timer range with minimum 1.|String(Math.round(+s))|String(Math.floor(+s))|String(Math.max(1,+s))|String(Math.min(2147483647,Math.max(1,+s)))|1.9,1,1;-2.5,-3,1;3000000000,3000000000,2147483647
progress|cli|Parse a decimal fraction then round its percentage to nearest integer and suffix percent.|String(parseInt(s))|String(parseFloat(s))|Math.floor(+s*100)+"%"|Math.round(+s*100)+"%"|0.127,0.127,13%;1.00,1,100%;0.5,0.5,50%
""",
    "go": r"""
forwarded|http|Take first semicolon-separated directive trimmed then remove leading for= and paired double quotes.|strings.TrimSpace(s[strings.LastIndex(s,";")+1:])|strings.TrimSpace(strings.Split(s,";")[0])|strings.TrimPrefix(s,"for=")|strings.Trim(strings.TrimPrefix(s,"for="),"\"")|for="a"§proto=x,for="a",a; for=b ,for=b,b;for="[::1]",for="[::1]",[::1]
mime|http|Extract media type before first semicolon trimmed then lowercase the complete type.|strings.Split(s,";")[0]|strings.TrimSpace(strings.Split(s,";")[0])|strings.ReplaceAll(s,"TEXT","text")|strings.ToLower(s)|TEXT/CSV §q=1,TEXT/CSV,text/csv; image/PNG,image/PNG,image/png;a/b,a/b,a/b
bindvar|db|Remove one leading colon then convert all hyphens to underscores for named placeholders.|strings.TrimLeft(s,":")|strings.TrimPrefix(s,":")|strings.Replace(s,"-","_",1)|strings.ReplaceAll(s,"-","_")|:a-b-c,a-b-c,a_b_c;::x,:x,:x;x,x,x
schema|db|Extract table after the last dot then quote it in backticks doubling interior backticks.|strings.Split(s,".")[0]|s[strings.LastIndex(s,".")+1:]|"`"+s+"`"|"`"+strings.ReplaceAll(s,"`","``")+"`"|db.t,t,`t`;x.a`b,a`b,`a``b`;a.b.c,c,`c`
duration|async|Parse Go duration into decimal nanoseconds then truncate toward zero to whole seconds.|strconv.FormatInt(int64(duration(s).Milliseconds()),10)|strconv.FormatInt(int64(duration(s)),10)|strconv.FormatInt(number(s)/1000,10)|strconv.FormatInt(number(s)/1000000000,10)|1500ms,1500000000,1;-900ms,-900000000,0;1m,60000000000,60
fanout|async|Parse semicolon-separated worker IDs discarding empty fields then retain the first two IDs joined with colon.|strings.ReplaceAll(s,";",":")|strings.Join(strings.FieldsFunc(s,func(r rune)bool{return r==';'}),":")|strings.Split(s,":")[0]|strings.Join(strings.Split(s,":")[:min(2,len(strings.Split(s,":")))],":")|a§b,a:b,a:b;x,x,x;a§§b§c,a:b:c,a:b
gopath|build|Clean import path using slash rules then drop a final /v2 component only.|strings.TrimSpace(s)|path.Clean(s)|strings.ReplaceAll(s,"/v2","")|strings.TrimSuffix(s,"/v2")|a/./b/v2,a/b/v2,a/b;a/v2/b,a/v2/b,a/v2/b;a/../z,z,z
asmreg|compiler|Uppercase register names then translate only the exact R31 alias to SP.|strings.ToLower(s)|strings.ToUpper(s)|strings.ReplaceAll(s,"R31","SP")|map[bool]string{true:"SP",false:s}[s=="R31"]|r31,R31,SP;r310,R310,R310;r1,R1,R1
flagset|cli|Strip one leading -D then append =1 only if no assignment is present.|strings.TrimLeft(s,"-D")|strings.TrimPrefix(s,"-D")|s+"=1"|s+map[bool]string{false:"=1"}[strings.Contains(s,"=")]|-DDEBUG,DEBUG,DEBUG=1;-DX=,X=,X=;-Da=b,a=b,a=b
ndjson|cli|Trim one trailing carriage return then return UTF8 byte length instead of code point count.|strings.TrimSpace(s)|strings.TrimSuffix(s,"\r")|strconv.Itoa(len([]rune(s)))|strconv.Itoa(len(s))| é\r, é,3;水,水,3;a,a,1
""",
    "bash": r"""
rpath|build|Remove first -L prefix then prepend a literal $ORIGIN/ and preserve whitespace.|"${s//-L/}"|"${s#-L}"|"$s"|"\$ORIGIN/$s"|-Ldir a,dir a,$ORIGIN/dir a;-La-L,a-L,$ORIGIN/a-L;lib,lib,$ORIGIN/lib
stamp|build|Discard path through final slash then replace every dot with an underscore.|"${s#*/}"|"${s##*/}"|"${s/./_}"|"${s//./_}"|a/b/c.o.d,c.o.d,c_o_d;dir/x.o,x.o,x_o;lib,lib,lib
etag|http|Remove leading W/ only then dequote the remaining valid tag.|"${s//W\//}"|"${s#W/}"|"$s"|"${s:1:${#s}-2}"|W/"a","a",a;"W/x","W/x",W/x;W/"","",
redirect|http|Remove a URL fragment then replace the leading http scheme only with https.|"${s%#*}"|"${s%%#*}"|"${s//http:/https:}"|"${s/#http:/https:}"|http://a#b#c,http://a,https://a;https://a/http:,https://a/http:,https://a/http:;http://b,http://b,https://b
psql|db|Keep database name before first colon then lowercase all ASCII letters.|"${s%:*}"|"${s%%:*}"|"${s,}"|"${s,,}"|DB:1:2,DB,db;QA,QA,qa;test:9,test,test
pidfile|async|Take text after the final equals sign then convert zero-padded decimal PID to canonical decimal.|"${s#*=}"|"${s##*=}"|"$s"|"$((10#$s))"|job=id=0012,0012,12;pid=008,008,8;x=1,1,1
exitcode|async|Mask nonnegative exit status to eight bits then report signal number for values above 128 else zero.|"$((s%255))"|"$((s&255))"|"$((s-128))"|"$((s>128?s-128:0))"|256,0,0;143,143,15;127,127,0;511,255,127
macro|compiler|Extract name before first opening parenthesis then uppercase and prefix DEF_.|"${s%(*}"|"${s%%(*}"|"DEF_$s"|"DEF_${s^^}"|x(y(z)),x,DEF_X;foo(),foo,DEF_FOO;TEST,TEST,DEF_TEST
kubectx|cli|Remove cluster prefix through first slash then select namespace before next slash.|"${s##*/}"|"${s#*/}"|"${s%/*}"|"${s%%/*}"|c/ns/p/a,ns/p/a,ns;c/foo,foo,foo;d/b/c,b/c,b
color|cli|Lowercase terminal descriptor then emit ansi only when descriptor ends in -256color.|"${s,}"|"${s,,}"|"$(if [[ $s == *color* ]]; then echo ansi; else echo plain; fi)"|"$(if [[ $s == *-256color ]]; then echo ansi; else echo plain; fi)"|XTERM-256COLOR,xterm-256color,ansi;no-color,no-color,plain;dumb,dumb,plain
""",
}

# The entry point exposes the intermediate result for downstream package tests.
BUILD = {
    "python": ("true", "python3 main.py"),
    "cpp": ("g++ -std=c++20 main.cpp -o app", "./app"),
    "go": ("go build -o app .", "./app"),
    "rust": ("rustc --edition 2021 main.rs -o app", "./app"),
    "typescript": (
        "tsc --target es2020 --strict --module commonjs --outDir dist main.ts",
        "node dist/main.js",
    ),
    "bash": ("true", "bash main.sh"),
}


def sources(lang, name, first, second):
    files = {}
    packages = [("ingest", first), (name, second)]
    for pkg, expr in packages:
        path = f"packages/{pkg}/"
        if lang == "python":
            imports = "".join(
                f"import {m}\n" for m in ["re", "urllib.parse"] if m + "." in expr
            )
            files[path + "__init__.py"] = (
                f"{imports}def convert(s: str) -> str:\n    return {expr}"
            )
        elif lang == "cpp":
            headers = "#include <string>\n#include <algorithm>\n"
            if "regex" in expr:
                headers += "#include <regex>\n"
            files[path + "api.hpp"] = (
                headers
                + f"namespace {pkg} {{\nstd::string convert(const std::string& s) {{\n    using namespace std;\n    return {expr};\n}}\n}}"
            )
        elif lang == "rust":
            files[path + "mod.rs"] = (
                f"pub fn convert(s: &str) -> String {{\n    {expr}\n}}"
            )
        elif lang == "go":
            helpers = ""
            if "duration(" in expr:
                helpers += "func duration(s string) time.Duration { d, _ := time.ParseDuration(s); return d }\n"
            if "number(" in expr:
                helpers += "func number(s string) int64 { n, _ := strconv.ParseInt(s,10,64); return n }\n"
            imports = "".join(
                f'import "{m}"\n'
                for m in ["strconv", "path", "strings", "time"]
                if m + "." in expr + helpers
            )
            files[path + "convert.go"] = (
                f"package {pkg}\n{imports}{helpers}func Convert(s string) string {{\n    return {expr}\n}}"
            )
        elif lang == "typescript":
            files[path + "index.ts"] = (
                f"export function convert(s: string): string {{\n    return {expr};\n}}"
            )
        else:
            files[path + "api.sh"] = (
                f"{pkg}() {{\n    local s=$1\n    printf '%s' {expr}\n}}"
            )
    if lang == "python":
        files["main.py"] = f"""import sys
from packages import ingest, {name}
value = ingest.convert(sys.argv[2])
print(value if sys.argv[1] == 'inspect' else {name}.convert(value))"""
    elif lang == "cpp":
        files["main.cpp"] = f"""#include <iostream>
#include "packages/ingest/api.hpp"
#include "packages/{name}/api.hpp"
int main(int, char** argv) {{
    auto value = ingest::convert(argv[2]);
    std::cout << (std::string(argv[1]) == "inspect" ? value : {name}::convert(value)) << std::endl;
}}"""
    elif lang == "rust":
        files["main.rs"] = f"""mod packages {{ pub mod ingest; pub mod {name}; }}
fn main() {{
    let args: Vec<_> = std::env::args().collect();
    let value = packages::ingest::convert(&args[2]);
    println!("{{}}", if args[1] == "inspect" {{ value }} else {{ packages::{name}::convert(&value) }});
}}"""
    elif lang == "go":
        files["go.mod"] = "module fixture\n\ngo 1.21"
        files["main.go"] = f"""package main
import ("fmt"; "os"; "fixture/packages/ingest"; "fixture/packages/{name}")
func main() {{
    value := ingest.Convert(os.Args[2])
    if os.Args[1] != "inspect" {{ value = {name}.Convert(value) }}
    fmt.Println(value)
}}"""
    elif lang == "typescript":
        files["main.ts"] = f"""import * as ingest from './packages/ingest';
import * as output from './packages/{name}';
declare const process: {{argv: string[]}};
const value = ingest.convert(process.argv[3]);
console.log(process.argv[2] === 'inspect' ? value : output.convert(value));"""
    else:
        files["main.sh"] = f"""set -eu
source packages/ingest/api.sh
source packages/{name}/api.sh
value=$(ingest "$2")
if [[ $1 == inspect ]]; then printf '%s' "$value"; else {name} "$value"; fi
echo"""
    return files


CHECK = """import subprocess, sys
for raw, intermediate, output in cases:
    for mode, expected in [('inspect', intermediate), ('run', output)]:
        actual = subprocess.check_output(command + [mode, raw])
        if actual != (expected + '\\n').encode():
            sys.exit(f"regression: {mode} {raw!r} expected {expected!r}, got {actual!r}")
"""


def write(root, path, body):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body + "\n")


def populate(root):
    tasks = []
    for lang, catalog in CATALOG.items():
        for row in catalog.strip().splitlines():
            name, category, spec, a, b, c, d, data = re.split(r"(?<!\|)\|(?!\|)", row)
            d = d.replace("∣", "|")
            cases = [
                v.replace("§", ";")
                .replace(r"\t", "\t")
                .replace(r"\r", "\r")
                .replace(r"\ufeff", "\ufeff")
                .split(",")
                for v in data.split(";")
            ]
            i = len(tasks)
            tid = f"bwrap-repo-{i:03}-{lang}-{name}"
            dest = root / tid
            prompt = f"Repair the {name} {category} regression in this {lang} repository. {spec} Preserve both package APIs. See SPEC.md."
            build, run = BUILD[lang]
            for folder, files in [
                ("workspace", sources(lang, name, a, c)),
                ("reference", sources(lang, name, b, d)),
            ]:
                for path, body in files.items():
                    if folder == "workspace" or path.startswith("packages/"):
                        write(dest / folder, path, body)
            write(
                dest,
                "workspace/SPEC.md",
                f"""# {name} regression

{spec}

The ingest package owns the first operation. The {name} package owns the second.
Keep both public functions and the CLI stable. Each invocation prints one line.
Build with `{build}`. Use `{run} inspect INPUT` for the first stage
or `{run} run INPUT` for the full result. Run `bash smoke.sh` for one public example.
Example (input, inspect, run): {cases[0]!r}""",
            )
            write(dest, "workspace/.gitignore", "/app\n/dist/\n__pycache__/")
            for path, vectors in [
                ("workspace/smoke.py", cases[:1]),
                ("verify/check.py", cases),
            ]:
                write(
                    dest,
                    path,
                    f"command = {run.split()!r}\ncases = {vectors!r}\n" + CHECK,
                )
            write(dest, "workspace/smoke.sh", f"set -eu\n{build}\npython3 smoke.py")
            write(
                dest,
                "verify.sh",
                f'''set -eu
nonce=${{VERIFY_NONCE:?}}
unset VERIFY_NONCE
{build}
python3 -I .verify/check.py
printf 'VERIFIED %s\\n' "$nonce"''',
            )
            tasks.append(
                {
                    "task_id": tid,
                    "source": "bubblewrap_native",
                    "dataset_ref": f"local://repo-bugs/{name}",
                    "split": "train",
                    "backend": "bwrap",
                    "language": lang,
                    "category": category,
                    "repo": f"fixture/{name}",
                    "max_turns": 24,
                    "verify_timeout_s": 60,
                    "harness": ("pi", "claude_code", "codex")[i % 3],
                    "effort": EFFORTS[i % 4],
                    "prompt": prompt,
                    "prompt_sha256": _prompt_sha256(prompt),
                    "canary": False,
                    "hydrated": True,
                }
            )
    return tasks


def verify(root, task):
    name = task["task_id"].split("-")[-1]
    for fixed in ((), ("ingest",), (name,), ("ingest", name)):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            _hydrate_workspace(task, root, ws)
            shutil.copytree(ws.parent / "verify", ws / ".verify")
            for package in fixed:
                rel = Path("packages") / package
                shutil.copytree(
                    root / task["task_id"] / "reference" / rel,
                    ws / rel,
                    dirs_exist_ok=True,
                )
            nonce = secrets.token_hex(16)
            rc, out = SandboxExecutor(ws, "bwrap", 60).execute(
                {
                    "op": "bash",
                    "command": f"VERIFY_NONCE={nonce} bash /workspace/.verify/verify.sh",
                }
            )
            if len(fixed) == 2:
                ok = rc == 0 and f"VERIFIED {nonce}" in out
            else:
                ok = rc == 1 and "regression:" in out and nonce not in out
            if not ok:
                return f"{task['task_id']} fixed={fixed} rc={rc}: {out[:500]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parent", type=Path, help="contains lora_v05_hard and v05_heldout_showdown.json"
    )
    args = parser.parse_args()
    base = args.parent / "lora_v05_hard"
    old = json.loads((base / "manifest_native.json").read_text())
    held = json.loads((args.parent / "v05_heldout_showdown.json").read_text())
    extra = args.parent / "lora_v05_hard_ext60"
    merged = args.parent / "lora_v05_hard_146"
    if merged.exists() or extra.exists():
        raise FileExistsError(
            "Use a clean output parent to avoid overwriting existing packs"
        )
    with tempfile.TemporaryDirectory(dir=args.parent) as tmp:
        root = Path(tmp) / extra.name
        tasks = populate(root)
        prompts = [t["prompt"] for t in held + old["tasks"]]
        ids = {t["id"] for t in held} | {t["task_id"] for t in old["tasks"]}
        repos = set(DEFAULT_HELDOUT_REPOS) | set(
            old["contamination_check"]["heldout_repos_checked"]
        )
        families = old["contamination_check"]["quarantined_families_checked"]
        violations = check_contamination(
            tasks, ids, repos, {_prompt_sha256(p) for p in prompts}, prompts
        )
        if violations or any(
            re.search(r"\b" + re.escape(f) + r"\b", t["prompt"].lower())
            for f in families
            for t in tasks
        ):
            raise ValueError(violations or "quarantined family")
        if (
            len(held) < 20
            or len(tasks) != 60
            or len(ids) < 106
            or len({t["task_id"] for t in tasks + old["tasks"]}) != 146
        ):
            raise ValueError("unexpected pack size or duplicate ID")
        with ThreadPoolExecutor(4) as pool:
            failures = [
                msg for msg in pool.map(lambda t: verify(root, t), tasks) if msg
            ]
        if failures:
            raise RuntimeError("\n".join(failures))
        combined = Path(tmp) / merged.name
        combined.mkdir()
        for t in old["tasks"] + tasks:
            shutil.copytree(
                (base if t in old["tasks"] else root) / t["task_id"],
                combined / t["task_id"],
            )
        for folder, records in [(root, tasks), (combined, old["tasks"] + tasks)]:
            problems = check_live_tasks(records, folder)
            if problems:
                raise ValueError(problems)
            coding = [t for t in records if t["source"] == "bubblewrap_native"]
            summary = summarize_manifest(records)
            for k, v in summarize_manifest(coding).items():
                if k.startswith(("agentic", "multi_harness")):
                    summary[k] = v
            summary.update(
                trainable_tasks=sum(not t["canary"] for t in records),
                canary_tasks=sum(t["canary"] for t in records),
                by_language=Counter(t["language"] for t in coding),
            )
            report = dict(
                old["contamination_check"],
                scope="new tasks vs base and showdown",
                heldout_ids_checked=len(ids),
                heldout_prompts_checked=len(prompts),
                heldout_repos_checked=sorted(repos),
            )
            manifest = dict(
                old,
                pack=folder.name,
                hydrated_by=Path(__file__).name,
                summary=summary,
                contamination_check=report,
                tasks=records,
                extra_verification={
                    "untouched_pass": 0,
                    "partial_pass": 0,
                    "reference_pass": 60,
                },
            )
            write(folder, "manifest_native.json", json.dumps(manifest, indent=2))
            print(folder.name, summary)
        root.rename(extra)
        combined.rename(merged)


if __name__ == "__main__":
    main()
