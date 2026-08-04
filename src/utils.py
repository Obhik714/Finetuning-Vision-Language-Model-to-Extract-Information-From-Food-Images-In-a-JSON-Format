from .prompt import SYSTEM_MESSAGE, USER_PROMPT
def format_data(sample):
  return {
      'messages':[
          {
              'role':'system',
              'content':[{'type':'text', 'text':SYSTEM_MESSAGE}]
          },
          {
              'role':'user',
              'content':[
                  {'type':'image', 'image':sample['image']},
                  {'type':'text', 'text':USER_PROMPT}
              ]
          },
          {
              'role':'assistant',
              'content':[{'type':'text', 'text':sample['output_label_json']}]
          }
      ]
  }