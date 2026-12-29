import os
import re
import sys
sys.path.insert(0, os.path.abspath('..'))

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.todo',
    'sphinx.ext.mathjax',
]

templates_path = ['_templates']

source_suffix = '.rst'

master_doc = 'index'

project = u'arlpy'
copyright = u'2016-2026, Mandar Chitre'
author = u'Mandar Chitre'

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'setup.py')) as f:
    release = re.search(r"version='([^']+)'", f.read()).group(1)
version = release

language = 'en'

exclude_patterns = []

pygments_style = 'sphinx'

todo_include_todos = True

html_theme = 'sphinx_rtd_theme'

html_static_path = ['_static']

html_show_sourcelink = False

html_show_sphinx = False

htmlhelp_basename = 'arlpydoc'

latex_elements = {}

latex_documents = [
    (master_doc, 'arlpy.tex', u'arlpy Documentation',
     u'Mandar Chitre', 'manual'),
]

man_pages = [
    (master_doc, 'arlpy', u'arlpy Documentation',
     [author], 1)
]

texinfo_documents = [
    (master_doc, 'arlpy', u'arlpy Documentation',
     author, 'arlpy', 'One line description of project.',
     'Miscellaneous'),
]

